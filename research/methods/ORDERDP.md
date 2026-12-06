# OrderDP: implementation and comparison contract

On 2026-11-30 I checked my implementation against [Jin et al., ICLR 2026 / arXiv v1](https://arxiv.org/html/2606.08574v1), the [official CIFAR policy](https://github.com/shengze-xu/OrderDP/blob/main/cifar/orderDP/orderDP.py), and [training entry point](https://github.com/shengze-xu/OrderDP/blob/main/cifar/orderDP_example.py). In an earlier audit I recorded policy blob `6ee0fa7041074996204746d3cf57fff72bf8ac49`; for this check I read the live main branch. I could not verify a repository-wide source license. I implemented the policy separately without importing or bundling upstream code.

## Verified academic rule

The paper samples uniform candidates without replacement, retains their top cached-loss examples, and optimizes an unweighted selected mean. Only active examples refresh scores. Its unbiasedness target is a surrogate, not generally full-data empirical risk. For strictly descending rank j, retention probability is

`p_j = sum_h C(j-1,h) C(N-j,s-1-h) / C(N,s)`, with `max(0,s-1-(N-j)) <= h <= min(q-1,j-1)`.

The selected-mean expectation is `sum_j p_j L_j / q`. Candidate inclusion `s/N` does not imply positive retained inclusion: some low ranks can have zero probability. Neither the implementation nor this comparison uses inverse inclusion weights. Theory does not establish universal losslessness for nonconvex networks with stale scores.

## Official implementation details

The authors’ CIFAR implementation initializes all cached scores to 3, computes `s=int(random_len_ratio*N)` and `q=int(top_q_ratio*s)`, uses NumPy choice, CPU `torch.topk(..., sorted=False)`, and shuffles the retained set. Scores are detached pre-update training losses; returned loss is an ordinary mean. No full score calibration occurs. Both sampler annealing branches prune, so delta does not restore full data. Constructor reset uses seed 0; first iterator reset uses seed 1. Tie membership follows PyTorch topk, without stable index guarantees.

The training entry point uses label smoothing, augmentation and OneCycleLR. Those settings are separate from the pruning rule. I used the shared trainer to compare selection rules under common conditions. That comparison does not reproduce the paper’s accuracy experiment.

## Local scoped adaptation

`src.strategies.orderdp.OrderDPStrategy` consumes eligible training IDs and existing Trainer observations. I used `.8, .625` as defaults to target 50% retention. I chose those values for the comparison without assuming they were optimal. Both ratios and realized integer counts must be recorded. Zero retained counts raise rather than silently clamp. There is no class balancing, exploration floor, forced inclusion, annealing, or warmup.

An isolated RandomState seeded `seed + epoch + 1` preserves the official first-epoch seed convention at seed zero while avoiding global random-state mutation. Train observations update only active IDs after optimizer processing using already computed pre-update losses. This timing leaves next-epoch cached values unchanged relative to upstream. Single-process CPU selection is supported; distributed execution is not claimed. The strategy owns the official selected permutation; loader reshuffling would change batch order and must be disclosed.

Checkpoint state includes IDs, ratios, seed, scores, current selection and epoch. Same-epoch refresh is idempotent for resume. Torch/NumPy versions matter for tied-score parity.

## Cost and verification

No scoring forward pass is added. CPU float32 score storage costs `4*N` bytes, alongside O(N) ID/index objects and O(s+q) selection arrays; NumPy sampling can use O(N) workspace. Top-k and shuffle incur CPU cost each epoch. Training processes q examples per complete epoch with no full-data tail. Log selection, observation transfer/cache and optimizer costs; do not report a constant-memory implementation or infer speedup solely from retained count.

In the original project I used synthetic CPU tests to check rounding, top-q membership, direct official-recipe parity including ties, exhaustive combinatorial inclusion, surrogate expectation, score staleness, no global RNG mutation, checkpoint continuation and absence of annealing. These tests checked the selection policy. I used no dataset or accelerator for this check, so it provides no evidence about end-to-end accuracy.
