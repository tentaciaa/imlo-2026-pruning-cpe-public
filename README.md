# IMLO 2026 — Image data pruning and CPE

I wanted to know whether I could shorten training by skipping images while preserving classification accuracy. I tested pruning methods on iWildCam, where the camera that took an image matters: a model can perform differently at a location it has never seen.

I also used the Counterfactual Pruning Evaluator (CPE) to look at a smaller question. At a particular training step, which of two images could I skip with less effect on validation loss?

## Check the main results

I included the saved validation counts and timings so you can check my calculations offline.

Unzip the archive, open a terminal in the folder containing this README, and run this command with Python 3.12. Leave assertions enabled (the default). The checks use only the Python standard library and run on a CPU.

```sh
python3 -B verify_results.py
```

The script recalculates Top-1 accuracy, Macro F1 and Macro Recall from 28 saved confusion matrices: one for familiar cameras and one for unseen cameras in each of 14 training runs. It also compares the recorded run times.

Two numbers in the output refer to different parts of the project:

### Training time.

When I randomly removed 25% of the training images, accuracy on unseen-camera validation images was 4.8894 percentage points higher and end-to-end run time was 24.4808% lower than with the full dataset, averaged over two paired seeds. This setting met all four of my quality and time criteria on one of the two seeds.
### CPE evaluation time.

To compare skipping image A with skipping image B, I could run just those two alternatives. Adding a third branch, which keeps both images, also lets me measure whether skipping either image helped. Across 24 paired decisions, both plans preferred the same omission. The median of the 24 paired reductions in evaluation time was 27.7314%.

Across the 14 training runs, the records total 13,174,204 image presentations and 103,016 optimizer updates.

### Check individual CPE decisions (optional)

```sh
python3 -B -m unittest discover -s tests -p 'test_cpe*.py'
python3 -B -m cpe archive --output cpe-output
python3 -B research/cpe_stage5_2_20261205/plan_capabilities.py
python3 -B research/cpe_stage5_2_20261205/horizon_analysis.py
```

- The first command runs 33 tests.
- The second recreates the original 18 decision scores. The rule chose the image whose omission gave the lower validation loss in 8 of those 18 cases. Choose a fresh output folder if you repeat that command.
- The last two commands regenerate tables for the 24 paired decisions and show how the preferred omission changed on six decisions when I measured the loss after fewer follow-up training updates.

## Running the models again

The ZIP lets you recalculate results from my saved measurements. To produce new predictions, you need the [iWildCam-WILDS v2.0 images](https://wilds.stanford.edu/datasets/), data manifests, trained weights and PyTorch. For training from scratch, start with the [dataset preparation notes](docs/iwildcam.md).

Replaying the exact CPE branches also requires the original checkpoints, pilot training pool and integrity manifests, which I left out of the ZIP. The timings above came from Apple Silicon; measuring them again requires a new hardware run.

## Study notes

- I recorded the training setup in the [frozen iWildCam protocol](results/iwildcam_main/PROTOCOL.md).
- For CPE, I explain how I chose the original 18 decisions in the [English translation of my preregistration](research/original_method/ayni_karar_20261203/PREREGISTRATION.en.md).
- The [sensitivity and reuse analysis](research/cpe_stage5_2_20261205/SENSITIVITY_AND_REUSE.md) shows how often the preferred omission changed when I used fewer validation images or fewer follow-up updates.

I kept the original names and text of files used in integrity checks. In the archived decision summaries, the group label `tümü` means “all decisions.”
