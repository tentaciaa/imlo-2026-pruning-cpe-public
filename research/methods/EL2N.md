# EL2N: Error L2-Norm

## Source and original problem

Paul, Ganguli, and Dziugaite (NeurIPS 2021) ask whether early training signals can identify removable examples while preserving generalization. EL2N is Definition 2.3; GraNd is Definition 2.1 in [the original paper, Sections 2–3](https://proceedings.neurips.cc/paper/2021/file/ac56f8fe9eea3e4a365f29f0f1957c55-Paper.pdf).

## Definition and interpretation

For input x_i, one-hot label y_i in R^K, parameters theta_t after training time t, and softmax probabilities p_theta_t(x_i),

    EL2N_t(i) = E[ ||p_theta_t(x_i) - y_i||_2 ].

The expectation is over the randomness generating the trained parameters, conditional on the training dataset and procedure. Its practical estimator with R independent runs is

    s_i = (1/R) sum_r sqrt(sum_k (p_{r,t,k}(x_i) - y_{i,k})^2).

I average the norm from each run. Averaging probability vectors, squared norms or gradients would give different estimators. One checkpoint gives a noisy single-realization estimate. The original formula is unsquared.

Writing c for the observed class, I get

    ||p-y||_2^2 = (1-p_c)^2 + sum_{k != c} p_k^2.

Thus the score measures how far the probability vector is from the observed label. For fixed correct-class probability it also depends on how incorrect probability is distributed. It is not just the misclassification indicator or cross-entropy. For K >= 2, 0 <= ||p-y||_2 <= sqrt(2), with endpoints interpreted as limits for finite softmax logits. At exactly uniform predictions every sample has score sqrt(1-1/K), whatever its input or class.

Differentiating cross-entropy with respect to the **logits** gives p-y. To obtain the parameter gradient, I also need the model’s logit Jacobian.

## Selection and dependency

A basic baseline retains the largest scores at a specified budget and retrains a fresh model; ties need a documented rule. Any exclusion of the highest tail is a separate validation-tuned selection rule. Scores depend on the model, training stage, initialization, optimizer, data augmentation and dataset through theta_t. At a fixed theta_t they contain no explicit comparison with other retained samples. They are prediction-error proxies, not leave-one-out generalization measurements.

## Approximation assumptions

With logit Jacobian J_i (K by P), the parameter gradient is J_i^T(p_i-y_i). Taking its squared norm gives (p_i-y_i)^T J_i J_i^T(p_i-y_i). EL2N is proportional to GraNd at a fixed state if J_i J_i^T is approximately a common scalar multiple of the identity across examples. The paper motivates such an approximation using logit-gradient geometry (Section 2.2); it is not an identity for arbitrary networks. If the scalar varies by run, averaging also needs care.

## How I count scoring and training costs

Let N be examples, K classes, P parameters, E_s warm-up epochs, R scoring runs, F and B single-example forward and backward costs, and M live activation memory. A separate scoring sweep requires RN forwards, no scoring backward passes, and O(RNK) residual arithmetic. Warm-up costs approximately R E_s N(F+B), excluding optimizer details. Streaming scores use O(N) accumulators and O(K) per-example output memory in addition to model O(P), optimizer state and activations. A batch of b examples uses O(bK) outputs. All R checkpoints need not coexist.

These are costs of a specified implementation, not an architecture-independent runtime claim. Collecting predictions during training can avoid a separate sweep but evaluates samples at different model states; document that protocol. Full sorting costs O(N log N); threshold selection can use linear expected time. I count final training, validation search and preprocessing separately.

## Relevance and open checks

EL2N offers an inexpensive scoring sweep once warm-up exists. The question I left open here was whether stable rankings and subgroup coverage justify the cost of warm-up and multiple runs. Before defining TCS, I wanted to check how the score relates to conditional marginal utility, how it responds to noise and what happens when entire clusters disappear. The toy examples provide no measurements of Places365 accuracy or ResNet-18 runtime on MPS.

In my full project notes, the worked examples are in `research/mathematical-analysis/EL2N_GRAND_WORKED_EXAMPLES.md`, with the cost analysis in `research/COMPUTATIONAL_COMPLEXITY.md` and the remaining questions in `research/MATHEMATICAL_LIMITATIONS.md`. These are archival paths outside this compact release.
