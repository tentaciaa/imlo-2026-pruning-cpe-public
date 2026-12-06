"""Training membership/weight policies; algorithm implementations remain future work."""
from typing import Protocol, Any
from src.selectors import SelectionResult

class DynamicStrategy(Protocol):
    def refresh(self, state: Any) -> SelectionResult | None: ...
    def observe(self, observation: Any) -> None: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...

class StaticStrategy:
    def __init__(self, selection: SelectionResult | None = None):
        self.selection = selection
    def refresh(self, state):
        return self.selection
    def observe(self, observation):
        pass
    def state_dict(self):
        return {'selection': self.selection}
    def load_state_dict(self, state):
        self.selection = state['selection']

class ScoringSelectionStrategy:
    """Compose any scorer and selector at a configurable epoch cadence.

    context_factory(state) supplies fresh observations/checkpoints. request_factory
    (state, scores) builds a SelectionRequest. Both are injected, so no academic
    policy is encoded here. Stateful component state is saved when supported.
    """
    def __init__(self, scorer, selector, context_factory, request_factory, refresh_every=1, observer=None):
        if refresh_every < 1:
            raise ValueError('Refresh cadence must be positive')
        self.scorer, self.selector = scorer, selector
        self.context_factory, self.request_factory = context_factory, request_factory
        self.refresh_every, self.observer = refresh_every, observer
        self.selection = None

    def refresh(self, state):
        if self.selection is None or state.epoch % self.refresh_every == 0:
            context = self.context_factory(state)
            scores = self.scorer.score(context)
            request = self.request_factory(state, scores)
            scores.aligned(request.sample_ids)
            self.selection = self.selector.select(request)
            self.selection.validate_pool(request.sample_ids)
            if request.class_constraints:
                from collections import Counter
                label_by_id = dict(zip(request.sample_ids, request.labels))
                retained = Counter(label_by_id[sid] for sid in self.selection.sample_ids)
                if any(retained[label] < minimum for label, minimum in request.class_constraints.items()):
                    raise ValueError('Selector violated class minimum constraints')
            if len(self.selection.sample_ids) != request.count:
                raise ValueError('Selector returned a different retained count')
        return self.selection

    def observe(self, observation):
        if self.observer is not None:
            self.observer(observation)

    def state_dict(self):
        state = {'selection': self.selection}
        for name in ('scorer', 'selector', 'observer'):
            component = getattr(self, name)
            if hasattr(component, 'state_dict'):
                state[name] = component.state_dict()
        return state

    def load_state_dict(self, state):
        self.selection = state['selection']
        for name in ('scorer', 'selector', 'observer'):
            if name in state:
                getattr(self, name).load_state_dict(state[name])
