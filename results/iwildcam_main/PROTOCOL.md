# Frozen iWildCam main pruning comparison

All 129,809 official training images are eligible. All models use the standard-stem scratch
ResNet18 (182 outputs), FP32, MPS, 128 pixels, batch 128, four CPU threads, zero
loader workers, paired augmentation and the pilot's deterministic validation transforms.
SGD lr 0.1, momentum 0.9, weight decay 0.0005, constant learning rate, ten epochs.
For each paired seed block, use the same shuffled order of the entire eligible split
and identical initialization. Training and selection seeds differ by 100.
Frozen run order and hardware-time proxies are in frozen_config.json.

Full processes all examples. Random uses a fixed 75% or 50% subset. OrderDP uses a
0.8 candidate fraction and a 0.9375 or 0.625 top fraction. InfoBatch uses the 0.50
easy prune setting and delta 0.875. RePB uses the 0.40 prune setting and windows of
128. Nominal parameters and observed fractions will be reported separately. No extra
scoring model is trained. Each arm runs in a separate process. Both validation splits
are evaluated every epoch, after 49,152 presentations and at the first batch boundary
at or after 29 minutes for the 30-minute availability ceiling. No official test evaluation.
All time comparisons use already available complete metrics, without interpolation.
The primary endpoint is epoch ten. Incomplete fits remain incomplete.

Predefined practical acceptance against the same-seed Full terminal model: OOD
Top-1 loss <= 1 percentage point, fixed-182 Macro F1 and Macro Recall losses each
<= 0.10 points, and inclusive end-to-end time saving >= 10%. Time-to-target uses
each seed's Full terminal OOD accuracy minus one point. Report first crossing and
two consecutive observations separately. Retain seed-specific results, missing
attainments and matched-budget slack; two seeds do not establish equivalence.

Record per-sample ID/OOD predictions, processed training IDs, selection, visits,
returns, camera/sequence and train-only near-pair coverage. Rare means <=10 examples
in official training data. Record gradients, weights and batch tails. Flag a more than
twofold epoch OOD cross-entropy increase together with a >=10-point Top-1 fall.
Preserve endpoints and distinguish observations from causal hypotheses.

First execution creates an immutable 24h wall-clock deadline, including failures and
interruptions. The final two minutes are reserved for checkpointing. Host pressure,
worker RSS, disk and in-process MPS memory are sampled. A strict child lock
prevents overlapping MPS workers after supervisor interruption. Stop on critical
memory pressure or insufficient disk space. Retain atomic resumable state and
all completed artifacts. No other scientific phases are part of this campaign.
