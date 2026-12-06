# How validation size changes an omission decision

For each pair of training images, I reconstructed the rule's choice using the last training losses available at the time. For each validation image, I subtracted the cross-entropy (CE) after skipping the chosen image from the CE after skipping the other image. A positive mean gap favors the rule. Its gain over a uniform random choice, G, is half that mean gap. The gain available from the better of the two choices, g, is |G|. Reversing the choice changes the sign of G and leaves g unchanged.

I matched the IDs and labels of the same 256 validation images across both branches and decision panels. For each seed from 0 to 99, I took the first 32, 64, 128 and 256 images of one PCG64 permutation. These nested subsets let me test how the choice changes within these 256 images. They reuse the same validation outputs, so the 100 repeats are not independent validation sets.

I counted a reversal when the subset CE gap and the full 256-image gap had opposite signs. I counted changes to or from an exact tie separately. For a reversal, I measured its penalty as the absolute gap on all 256 images; otherwise I assigned zero penalty. I report the original 18 decisions and the later six separately. Their weights in the pooled results are 18/24 and 6/24.

| Panel | Images | Reversals / observations | Changes to or from a tie | Mean penalty | Penalty per reversal | Mean absolute gap error | Mean G | Mean g | ΣG/Σg¹ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 18 | 32 | 334/1800 | 0 | 0.000445 | 0.002399 | 0.003531 | 0.001101 | 0.003403 | 0.2463 |
| Original 18 | 64 | 249/1800 | 0 | 0.000126 | 0.000908 | 0.002214 | 0.001184 | 0.003348 | 0.3229 |
| Original 18 | 128 | 141/1800 | 0 | 0.000036 | 0.000456 | 0.001426 | 0.001257 | 0.003340 | 0.3656 |
| Original 18 | 256 | 0/1800 | 0 | 0.000000 | — | 0.000000 | 0.001279 | 0.003339 | 0.3831 |
| Later 6 | 32 | 159/600 | 0 | 0.000519 | 0.001958 | 0.003231 | 0.000017 | 0.002347 | 0.0621 |
| Later 6 | 64 | 132/600 | 0 | 0.000397 | 0.001804 | 0.002279 | 0.000100 | 0.002024 | 0.1003 |
| Later 6 | 128 | 76/600 | 0 | 0.000143 | 0.001126 | 0.001267 | 0.000068 | 0.001795 | 0.0655 |
| Later 6 | 256 | 0/600 | 0 | 0.000000 | — | 0.000000 | 0.000079 | 0.001701 | 0.0465 |
| Pooled 24 | 32 | 493/2400 | 0 | 0.000464 | 0.002256 | 0.003456 | 0.000830 | 0.003139 | 0.2122 |
| Pooled 24 | 64 | 381/2400 | 0 | 0.000193 | 0.001218 | 0.002230 | 0.000913 | 0.003017 | 0.2805 |
| Pooled 24 | 128 | 217/2400 | 0 | 0.000062 | 0.000691 | 0.001386 | 0.000960 | 0.002954 | 0.3175 |
| Pooled 24 | 256 | 0/2400 | 0 | 0.000000 | — | 0.000000 | 0.000979 | 0.002929 | 0.3342 |

¹ For each seed, I divided total gain by total available gain and then averaged those ratios. CE gaps and penalties are in nats per image. At n=256, every seed uses the same full validation set.

The script writes reversal rates and mean penalties to `validation_sensitivity.png` when rerun. The table above gives the values used in the figure.

## Close decisions and changes in ranking

| Panel | Images | Close decisions² | Reversal rate (close) | Reversal rate (other) | Reversed pairs of decisions³ | Classes (min–median–max) |
|---|---:|---:|---:|---:|---:|---:|
| Original 18 | 32 | 5 | 37.4% | 11.3% | 2531/15300 | 12–17–23 |
| Original 18 | 64 | 5 | 30.8% | 7.3% | 1676/15300 | 20–25–31 |
| Original 18 | 128 | 5 | 24.2% | 1.5% | 892/15300 | 29–35–39 |
| Original 18 | 256 | 5 | 0.0% | 0.0% | 0/15300 | 44–44–44 |
| Later 6 | 32 | 2 | 31.5% | 24.0% | 345/1500 | 12–17–23 |
| Later 6 | 64 | 2 | 26.0% | 20.0% | 268/1500 | 20–25–31 |
| Later 6 | 128 | 2 | 21.5% | 8.2% | 132/1500 | 29–35–39 |
| Later 6 | 256 | 2 | 0.0% | 0.0% | 0/1500 | 44–44–44 |

² I classified a decision as close when its absolute gap on all 256 images was at most 0.001. ³ I counted a pair of decisions when their ranking by G reversed relative to the 256-image ranking. The script records ties separately in `subset_rank_changes.csv`.

## When I can reuse a pair of outcomes

With the candidates and horizon held fixed, I can score the opposite choice using the same two CE arrays. This checks the algebra. An independent assessment of another rule would require separate evidence. Changing the candidates, training context or horizon calls for outcomes measured under those conditions. I reused stored outcomes for the subset analysis. The original runs had already paid for training and validation, and I did not time the subset analysis itself.

When the analysis runs, `observation_differences.csv` contains the two losses per image, and `subset_decisions.csv` records choices, gap signs, opportunities, regrets and gap errors. Relative error is undefined at a zero denominator. In `subset_loo.csv` I report how each seed and subset changes when I leave out one decision. My conclusions apply to the 256 images I examined.

## How small denominators affect the ratios

For two choices with g>0, G/g is either +1 or −1. Even a tiny gap can therefore change this ratio by two when its sign flips. I divided the absolute difference between the subset gap and the full gap by the absolute full gap. I excluded exact zero denominators from the mean relative error.

| Panel | Images | Mean relative error (close) | Mean relative error (other) | ΣG/Σg, 5th–95th percentile |
|---|---:|---:|---:|---:|
| Original 18 | 32 | 48.79 | 0.73 | -0.576 – 0.523 |
| Original 18 | 64 | 38.76 | 0.48 | 0.005 – 0.502 |
| Original 18 | 128 | 21.32 | 0.28 | 0.226 – 0.483 |
| Original 18 | 256 | 0.00 | 0.00 | 0.383 – 0.383 |
| Later 6 | 32 | 4.75 | 1.29 | -0.588 – 0.788 |
| Later 6 | 64 | 3.31 | 0.92 | -0.412 – 0.731 |
| Later 6 | 128 | 1.98 | 0.53 | -0.280 – 0.479 |
| Later 6 | 256 | 0.00 | 0.00 | 0.046 – 0.046 |

## Three rules scored on the same endpoints

| Panel | Rule | Decision accuracy | Mean G | Mean regret | Mean G/g | ΣG/Σg |
|---|---|---:|---:|---:|---:|---:|
| original_18 | frozen | 0.4444 | 0.001279 | 0.002060 | -0.1111 | 0.3831 |
| original_18 | opposite | 0.5556 | -0.001279 | 0.004618 | 0.1111 | -0.3831 |
| original_18 | uniform_expectation | 0.5000 | 0.000000 | 0.003339 | 0.0000 | 0.0000 |
| later_6 | frozen | 0.3333 | 0.000079 | 0.001622 | -0.3333 | 0.0465 |
| later_6 | opposite | 0.6667 | -0.000079 | 0.001780 | 0.3333 | -0.0465 |
| later_6 | uniform_expectation | 0.5000 | 0.000000 | 0.001701 | 0.0000 | 0.0000 |
| pooled_24 | frozen | 0.4167 | 0.000979 | 0.001950 | -0.1667 | 0.3342 |
| pooled_24 | opposite | 0.5833 | -0.000979 | 0.003908 | 0.1667 | -0.3342 |
| pooled_24 | uniform_expectation | 0.5000 | 0.000000 | 0.002929 | 0.0000 | 0.0000 |

I gave the two candidates equal probability to compute the expected result of random selection without another random draw or model run. I checked that reversing the choice negated G on every subset for all 24 decisions.
Reading the archives, checking IDs, labels and choices, and preparing the arrays took 0.014761 s. Summarizing the three rules in memory across all three panels took 0.000190 s. These are single local CPU measurements; they exclude the original cost of producing the endpoints.
The script reports class counts in `subset_classes.csv`, including count=0 for classes absent from a given subset.

## Leaving out one decision

| Panel | Lowest ΣG/Σg (decision omitted) | Highest ΣG/Σg (decision omitted) |
|---|---:|---:|
| Original 18 | -0.5829 (D11) | 0.5064 (D05) |
| Later 6 | -0.8600 (S4D02) | 0.5745 (S4D05) |

Leaving out a single decision could change the sign of the opportunity-weighted gain in either panel. I kept D11 and S4D02 in the primary analysis with the same per-decision weight as the other cases. At n=256 the preference must agree because I use the same images and losses. At smaller sizes the images recur across seeds and decisions, so I do not count the observed reversals as independent experiments.

## Continuation horizon

I use h for the number of training updates after the omission. Counting the shared context update and the omission update gives a training horizon of h+2 updates per path. I compared each decision with its own two-branch result at h=2.

| h | Decisions | Preferences differing from h=2 | Mean absolute change in CE gap | Mean G | Mean regret | Updates / training presentations / validation evaluations | Mean time (s) |
|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 6 | 4 | 0.003513 | -0.000222 | 0.000650 | 3 / 382 / 512 | 2.29 |
| 1 | 6 | 2 | 0.002893 | -0.000620 | 0.001271 | 5 / 638 / 512 | 3.09 |
| 2 | 6 | 0 | 0.000000 | -0.001691 | 0.003505 | 7 / 894 / 512 | 3.94 |

I included only arms that passed the checks recorded during the live run. Those checks matched the starting checkpoint, training context, candidates, choice, shared update inputs, and validation IDs and labels. I report both CE values, the change in preference, the signed gap, gain and regret for each decision in `horizon_comparison.csv`.
