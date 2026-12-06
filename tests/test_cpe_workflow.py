"""Framework-free execution tests. All updates, evaluations and state are test doubles."""
from copy import deepcopy
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

from cpe.metrics import analyze
from cpe.torch_state import TorchState
from cpe.workflow import Candidate, DecisionSpec, Sample, last_observed_loss, run_decision


def batch(label, size):
    return tuple(Sample(f"{label}-{i}", f"seed:{label}:{i}") for i in range(size))


def plan():
    action = batch("action", 128)
    candidates = tuple(Candidate(action[i].sample_id, 0.25) for i in (2, 11))
    return DecisionSpec("synthetic", candidates, batch("context", 128), action,
                        (batch("next", 128), batch("last", 128)), batch("val", 256),
                        ("omit_B", "full", "omit_A"))


class FakeBackend:
    def __init__(self):
        self.events = []
        self.steps = []
        self.inputs = []

    def synchronize(self):
        self.events.append("sync")

    def snapshot(self):
        self.events.append("snapshot")
        return deepcopy(self.state)

    def restore(self, state):
        self.events.append("restore")
        self.state = deepcopy(state)

    def update(self, inputs):
        self.events.append("update")
        self.steps.append(self.state.copy())
        self.inputs.append(inputs)
        self.state["updates"] += 1
        self.state["last_size"] = len(inputs)

    def validate(self, inputs):
        self.events.append("validate")
        self.inputs.append(inputs)
        self.state["updates"] = 999
        return len(self.steps) / 10


class WorkflowTests(TestCase):
    def test_metric_requests_select_only_two_plans(self):
        spec = plan()
        for request in (None, ["G_rule"], ["ratio_of_sums"], ["O_A"], ["mean_G", "L_full"]):
            with self.subTest(request=request):
                backend = FakeBackend()
                row = run_decision(spec, {"updates": 0}, backend, metrics=request)
                names = list(spec.branch_order)
                if request in (["G_rule"], ["ratio_of_sums"]):
                    names.remove("full")
                self.assertEqual(row["plan"]["planned_branches"], names)
                self.assertEqual(row["executed_branches"], names)
                self.assertEqual(list(row["branches"]), names)
                self.assertEqual(set(row["plan"]["requested_metrics"] or []), set(request or []))
                self.assertIsInstance(row["plan"]["full_reason"], str)
                self.assertNotIn("decision_loo", row)

    def test_invalid_request_rejected_before_backend_or_rule(self):
        for request in ([], ["unknown"], ["G_rule", "unknown"]):
            with self.subTest(request=request):
                backend, rule = FakeBackend(), Mock()
                with self.assertRaises(ValueError):
                    run_decision(plan(), {"updates": 0}, backend, rule, metrics=request)
                self.assertEqual(backend.events, [])
                rule.assert_not_called()

    def test_no_full_work_and_identical_omission_replays(self):
        spec = plan()
        observations = []
        for request in (None, ["G_rule"]):
            backend = FakeBackend()
            seen_branches = {}
            def validate(inputs):
                backend.events.append("validate")
                action, *continuation = backend.inputs[-3:]
                states = deepcopy(backend.steps[-3:])
                seen_branches[action] = (states, continuation, inputs)
                backend.state["updates"] = 999  # next branch must restore
                return 1.0 + (spec.action[2] in action)

            def select(candidates):
                self.assertEqual(set(backend.events), {"sync"})
                if request:
                    request.append("L_full")  # cannot alter the precommitted plan
                return last_observed_loss(candidates)

            backend.validate = validate
            row = run_decision(spec, {"updates": 0}, backend, select, metrics=request)
            full = request is None
            expected_branches = 3 if full else 2
            self.assertEqual(backend.events.count("restore"), 1 + expected_branches)
            self.assertEqual(backend.events.count("validate"), expected_branches)
            self.assertEqual(backend.events.count("update"), 10 if full else 7)
            self.assertEqual(sum(map(len, backend.inputs)), 1278 if full else 894)
            self.assertEqual(row["costs"]["optimizer_updates"], backend.events.count("update"))
            self.assertEqual(row["costs"]["processed_samples"], sum(map(len, backend.inputs)))
            self.assertEqual(row["costs"]["validation_samples"], 768 if full else 512)
            self.assertEqual(row["scientific_horizon"], 4)
            self.assertEqual(spec.action in seen_branches, full)
            self.assertEqual(row["selected_id"], spec.candidates[1].sample_id)
            if not full:
                self.assertEqual(row["plan"]["requested_metrics"], ["G_rule"])
                for field in ("L_full", "O_A", "O_B", "R", "O_oracle", "O_selected"):
                    self.assertIsNone(row[field])
            observations.append((row, seen_branches))
        (complete, all_traces), (relative, omit_traces) = observations
        del all_traces[spec.action]
        self.assertEqual(list(all_traces.items()), list(omit_traces.items()))
        for key in ("L_omit_A", "L_omit_B", "G_rule", "G_oracle", "regret", "correct", "fraction"):
            self.assertEqual(complete[key], relative[key])

    def test_archived_control_flow(self):
        spec = plan()
        backend = FakeBackend()
        source = {"updates": 0}
        rule_args = []

        def select(candidates):
            backend.events.append("select")
            rule_args.append(candidates)
            return last_observed_loss(candidates)

        out = run_decision(spec, source, backend, select)
        self.assertEqual(analyze([out])["aggregate"]["n"], 1)
        self.assertEqual(source, {"updates": 0})
        self.assertEqual(rule_args, [spec.candidates])
        self.assertEqual(out["selected"], "B")  # action-11 sorts before action-2
        self.assertEqual(out["scientific_horizon"], 4)
        self.assertEqual(out["costs"]["optimizer_updates"], 10)
        self.assertEqual(out["costs"]["processed_samples"], 1278)
        self.assertEqual(out["costs"]["validation_samples"], 768)
        self.assertEqual(backend.inputs[0], spec.context)
        self.assertEqual([s["updates"] for s in backend.steps], [0, 1, 2, 3, 1, 2, 3, 1, 2, 3])
        for i, omitted in enumerate((spec.candidates[1].sample_id, None, spec.candidates[0].sample_id)):
            start = 1 + 4*i
            expected = tuple(s for s in spec.action if s.sample_id != omitted)
            self.assertEqual(backend.inputs[start:start+4], [expected, *spec.continuation, spec.validation])
        events = ["select", "restore", "update", "snapshot"]
        for _ in range(3):
            events.extend(["restore", "update", "update", "update", "validate"])
        self.assertEqual([e for e in backend.events if e != "sync"], events)
        for i, e in enumerate(backend.events):
            if e in ("snapshot", "restore", "validate", "select"):
                self.assertEqual((backend.events[i-1], backend.events[i+1]), ("sync", "sync"))

    def test_horizon_and_invalid_spec(self):
        spec = plan()
        out = run_decision(replace(spec, continuation=()), {"updates": 0}, FakeBackend())
        self.assertEqual(out["scientific_horizon"], 2)
        self.assertEqual(out["costs"]["optimizer_updates"], 4)
        for changes in ({"validation": spec.context}, {"context": spec.action},
                        {"action": spec.action[20:]}, {"continuation": []},
                        {"branch_order": ("full",)*3}, {"validation": (spec.validation[0],)*2}):
            with self.subTest(changes=list(changes)), self.assertRaises(ValueError):
                replace(spec, **changes)
        backend = FakeBackend()
        with self.assertRaises(ValueError):
            run_decision(spec, {}, backend, lambda _: "absent")
        self.assertEqual(backend.steps, [])
        backend.validate = lambda _: float("nan")
        with self.assertRaises(ValueError):
            run_decision(spec, {"updates": 0}, backend)
        with self.assertRaises(ValueError):
            Candidate("invalid", float("inf"))


class StateAdapterTests(TestCase):
    def test_mock_framework_objects_restore_without_aliasing(self):
        model, submodule, opt, scheduler = Mock(), Mock(), Mock(), Mock()
        model.named_modules.side_effect = lambda: iter((("", model), ("bn", submodule)))
        model.training, submodule.training = True, False
        model.state_dict.return_value = {"weight": [2], "bn.running_mean": [1]}
        opt.state_dict.return_value = {"momentum_buffer": [3]}
        scheduler.state_dict.return_value = {"last_epoch": [7]}
        rng = {"python": [1], "numpy": [2], "torch": [3], "cuda": [4]}
        restore_rng = Mock()
        helpers = Mock(_rng_state=Mock(return_value=rng), _restore_rng=restore_rng)
        with patch.dict("sys.modules", {"src.training": helpers}):
            state = TorchState(model, opt, scheduler)
            snap = state.snapshot()
            model.state_dict.return_value["weight"][0] = 0
            rng["torch"][0] = 99
            for _ in range(2):
                submodule.training = True
                state.restore(snap)
                model.load_state_dict.assert_called_with({"weight": [2], "bn.running_mean": [1]}, strict=True)
                self.assertTrue(model.training)
                self.assertFalse(submodule.training)
                opt.load_state_dict.assert_called_with({"momentum_buffer": [3]})
                opt.load_state_dict.call_args.args[0]["momentum_buffer"][0] = 0
                scheduler.load_state_dict.assert_called_with({"last_epoch": [7]})
                opt.zero_grad.assert_called_with(set_to_none=True)
                self.assertEqual(restore_rng.call_args.args[0]["torch"], [3])
            for key, value in (("scheduler", None), ("module_modes", {}), ("rng", {}), ("scaler", {"scale": 1})):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    state.restore({**snap, key: value})
