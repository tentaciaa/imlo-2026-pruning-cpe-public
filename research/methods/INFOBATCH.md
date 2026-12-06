# InfoBatch: dynamic pruning and expectation rescaling

On 2026-11-25 I read the paper and its implementation to understand what InfoBatch’s rescaling guarantees. I did not run training or hardware benchmarks for this note. I use **P** for claims in the paper, **C** for behavior I found in the authors’ code, **D** for my mathematical analysis and **H** for questions that still needed an experiment.

## Sources and verified scope

**P.** Qin et al., *InfoBatch: Lossless Training Speed Up by Unbiased Dynamic Data Pruning*, ICLR 2024, [conference paper with appendices](https://proceedings.iclr.cc/paper_files/paper/2024/file/ad1d7a4df30a9c0c46b387815a774a84-Paper-Conference.pdf), Sections 2.2–2.3, Equations (3)–(6), Appendix B.1 Eq. (9). This is the conference version, not an assumption that all arXiv revisions agree. It maintains losses, randomly removes some below-mean examples, rescales their surviving peers and restores full data late in training. Table 6 reports CIFAR-100 ResNet-18 accuracy 78.2% for both full data and InfoBatch, with 33.8% saved cost; this is a reported setting, not a universal losslessness guarantee.

**C.** [Official implementation](https://github.com/NUS-HPC-AI-Lab/InfoBatch/blob/master/infobatch/infobatch.py), inspected `master` on the audit date, file blob `ef118f0b2f4e482234c949b58b9bd406f193b339`. Functions `InfoBatch.prune`, `update`, `IBSampler.reset` are the implementation evidence below. The default branch is master, not main. README documents per-sample losses and adjustment of step-based schedules to changing epoch length.

## Definition and objective

**D notation.** D has N samples z_i=(x_i,y_i); theta is parameters; ell_i(theta) is differentiable sample loss; g_i=grad_theta ell_i; L(theta)=N^-1 sum_i ell_i is full empirical risk. At epoch t, H_i is the most recently observed unweighted loss, Hbar=N^-1 sum H_i, A={i:H_i<Hbar}, a=|A|. Let r be the probability of pruning a low-score sample, q=1-r>0, and pi_i=q for i in A, otherwise 1. Paper Eqs. (3)–(4) supply this policy and the update: retained points get current losses; skipped points keep old scores. Importance changes with model/stage; it is an indirect loss proxy, not retrained marginal utility.

For inclusion indicator I_i, inverse inclusion weight w_i=1/pi_i, an exact fixed-parameter estimator is

    Ghat(theta) = (1/N) sum_i I_i g_i(theta)/pi_i.
    E[Ghat | history, theta] = (1/N) sum_i g_i(theta).

I get this finite-population identity by taking the expectation of each inclusion indicator. It assumes that every example has a positive chance of inclusion and that its gradient is fixed given the history. It needs neither independent inclusions nor fresh ranking scores. The weights/probabilities are held fixed during differentiation. It is not an equality of the complete SGD paths.

## Normalization: three different quantities

Let c=N^-1 sum pi_i=(N-a+qa)/N. Sampling a single retained observation from the distribution Q(i)=pi_i/(Nc) gives

    E_Q[g_i/pi_i] = grad L/c;
    E_Q[c g_i/pi_i] = grad L.

**P.** Eq. (6) and Appendix B.1 explicitly retain the factor 1/c in the objective. **D.** For fixed c>0, the minimizers agree, but gradient magnitudes do not. The factor can compensate approximately for fewer updates per epoch; it does not establish exact optimizer equivalence. Momentum, Adam, weight decay, changing theta, batch-dependent losses/BatchNorm and learning-rate timing require separate analysis. If probabilities depend on theta, do not differentiate through this derivation while ignoring that dependence.

For a fixed-size retained set of size m, exact inverse inclusion weights imply E[(1/m) sum retained w_i g_i]=(N/m)grad L. If m is random, replacing N with m is a ratio estimator and need not preserve even that constant-factor statement. Normalizing by sum of weights is another ratio estimator, not automatically unbiased.

**C.** `update` returns the mean of weighted minibatch losses, not the N-normalized Horvitz–Thompson sum. `prune` samples k=floor(q a) low-score indices without replacement and assigns weight 1/q. The actual inclusion probability is k/a. Therefore, at fixed theta, the expected low-score total is multiplied by k/(qa), unless qa is integer. For k=0, some inclusion probabilities are zero. This finite-population discrepancy is small only under a quantified large-a assumption. The code clips q into [.1,1], initializes all scores to 3 (paper says 1; both cause no initial below-mean points), and reseeds NumPy by sampler iteration.

## Variance, stale scores and late training

**D.** Under independent Bernoulli inclusion, covariance of the exact N-normalized estimator is

    Cov(Ghat) = (1/N^2) sum_i ((1-pi_i)/pi_i) g_i g_i^T.

This formula is not for the fixed-size author sampler; there cross-covariances matter. For uniform k-of-a low-score selection, the covariance of its inverse-weighted total is a^2(1-k/a) S_A/k, where S_A=(a-1)^-1 sum_A (g_i-gbar_A)(g_i-gbar_A)^T, for a>1,k>0. Divide by N^2 for Ghat. Large weights inflate noise; low loss does not guarantee small parameter-gradient norm, because the Jacobian also matters.

Staleness changes selection efficiency and variance but alone does not invalidate the fixed-theta identity if the actual pi_i are used. Across an epoch theta changes after previous inclusions, so conditioning on the evolving parameter can couple gradients and inclusion. A cached easy point may become hard while skipped. If a point remains in A for h independent epochs with retention q, its no-visit probability is (1-q)^h; this is an illustrative constant-policy calculation, not the deterministic-seed code's guarantee. Full-data final training removes pruning variance, adds work, and does not erase previous trajectory differences.

**C audit.** `IBSampler.reset` uses `iterations > stop_prune` and resets weights only at equality `iterations == stop_prune+1`, with stop_prune=num_epochs*delta. If stop_prune is noninteger, integer iterations never meet that equality, so old weights can persist into no-prune epochs. I found this edge case by reading the sampler. I did not measure its effect on accuracy. To map its counter to epochs, I would also need to trace the constructor and iterator resets. Any change to that behavior should be documented when comparing implementations.

## Complete limitation taxonomy

All mathematical observations in this table are **D**; realized severity is **H** unless explicitly documented above as P/C.

| Topic | What the mechanism does and does not establish |
|---|---|
| Static vs conditional contribution | Dynamic losses track training state; no Delta(i\|S)=U(S+i)-U(S) evaluation after retraining. |
| Exact/near duplicates and information redundancy | Equal-loss duplicates receive identical treatment; duplicates still add full multiplicity to the target empirical gradient. Matching that gradient preserves its redundancy. |
| Diversity and coverage | Positive inclusion mitigates permanent exclusion, but no geometric or class coverage constraint. |
| Gradient magnitude/direction | Neither is explicitly scored. Rescaling preserves fixed-state expected vectors under assumptions; loss ranking cannot distinguish equal-loss opposed gradients. |
| Useful difficulty vs label noise | High loss retains both; it cannot identify whether the label is wrong. |
| Easy essential, rare informative, group loss | Easy points can be skipped together; for independent Bernoulli pruning a low-score group of size b disappears with probability r^b in one epoch. Weighting cannot guarantee each realized group survives. |
| Validation dependence/overfitting | No validation gradient is intrinsic; tuning r/delta/optimizer on validation can overfit selection decisions. |
| Out-of-distribution generalization | Preserving training-risk gradients does not preserve an unknown shifted-distribution utility. |
| Architecture/initialization/stage | Losses, Jacobians, update order and stale-score classification all depend on them. |
| Overhead/scalability | O(N) state and scans are modest relative to gradients, but transfers, dataloading and synchronization can dominate small models or MPS. |

## End-to-end cost and dataset scales

**D.** Let F,B be one-example forward/backward cost, T total epochs, m_t retained count. Training costs approximately sum_t m_t(F+B), plus O(TN) score/threshold/sampling work and O(sum m_t) updates/transfers. No extra scoring training run, mandatory embeddings, validation gradients, pairwise comparisons, per-example parameter-gradient vectors or combinatorial optimization are needed. Loss values use ordinary forward passes. Final full-data epochs must be included in sum m_t. The advertised constant-time scoring is per example, not a constant total-dataset cost. Distributed synchronization and index/shuffle arrays add state and communication. Peak model/optimizer/activation memory remains plus O(N) scores, weights and indices.

One float32 scalar per example occupies 200,000 bytes for CIFAR-100 (N=50,000) and 7,213,840 bytes for Places365-Standard Small (N=1,803,460); two float32 arrays double those counts, excluding indices and temporaries. Neither array requires C classes per point. Theoretically linear storage makes Places365 plausible; no MPS feasibility, speed or accuracy is measured here. Host score updates in the inspected code require device-to-host transfers; its dataloader private-method patch is a portability concern. I kept the worked examples in `research/mathematical-analysis/INFOBATCH_WORKED_EXAMPLES.md` in the full project notes, outside this compact release.
