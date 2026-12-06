# Working with iWildCam

I used the official iWildCam-WILDS v2.0 training and validation splits. To check my results from the saved records, follow the [main README](../README.md). The instructions below are for working with the images or planning a new run.

## Prepare the data

I kept the images on disk. The loader stores paths, labels and metadata, then decodes each image when a batch needs it. The release metadata contains 182 labels, numbered 0–181, so I used a classifier with 182 outputs. Some earlier descriptions of the dataset give a count of 186.

For a new run, set up the Python environment and extract the [publisher's dataset](https://wilds.stanford.edu/datasets/) under `data/iwildcam-wilds-v2/`. You should see `metadata.csv` and the `train/` image directory there. The CLI expects the files to be present. From the repository root, create a manifest at a new path:

```sh
.venv/bin/python research_cli.py prepare-data --dataset iwildcam --root data/iwildcam-wilds-v2 --output data/manifests/iwildcam.json --seed 101 --execute
```

I kept the official validation split from unseen cameras (`val`, called `tuning_validation` in the manifest) separate from the familiar-camera split (`id_val`). The manifest excludes both official test splits. The command above uses all eligible training and validation images. For a pilot, `--training-count` and `--validation-count` select smaller, seeded subsets.

## Plan a training run

```sh
.venv/bin/python research_cli.py run --config configs/iwildcam.full.json --dry-run
```

I included five example configurations in `configs/`, one each for Full, Random, InfoBatch, RePB and OrderDP. Each has its own experiment ID, a 30-epoch limit and a 300-second cap, so a run can stop early. For the settings I actually used in the 14-run main comparison, see the [frozen protocol](../results/iwildcam_main/PROTOCOL.md). Use a separate working directory for new runs. A dry run shows the configuration; adding `--execute` starts training.

The examples initialize ResNet-18 from scratch and use FP32 on MPS. The device can also be set to `cpu`, `cuda` or `cuda:N`. An unavailable device raises an error. The model supports input sizes of at least 8 pixels. It uses the standard ResNet stem above 64 pixels and the small-image stem at 64 or below.

Random keeps one fixed, seeded subset. For the dynamic methods, I used per-image losses and kept the order returned by the selection rule. The training engine averages weighted losses over the batch. InfoBatch's pruning parameter applies to easy examples, so its value alone does not tell you how many images were skipped. My RePB implementation shuffles the metadata order once before applying its prefix, window and tail rules. For OrderDP, multiplying the candidate fraction by the fraction kept from those candidates gives the planned retention, subject to integer rounding. The [method notes](../research/methods/) give the sources and implementation choices.

## Evaluate a checkpoint

Replace `RUN_DIRECTORY` with a run from the training CLI. Actual evaluation requires its saved configuration, data manifest, images and a trusted model checkpoint.

```sh
.venv/bin/python research_cli.py evaluate --run-dir RUN_DIRECTORY --dry-run
.venv/bin/python research_cli.py evaluate --run-dir RUN_DIRECTORY --execute --trust-checkpoint
```

For checkpoint selection, the training CLI uses validation loss on the official `val` split. The evaluator reports Top-1 accuracy, a confusion matrix, class counts, and per-class precision, recall and F1. My primary macro averages give each of the 182 classes equal weight and count undefined scores as zero. Per-class accuracy is left undefined for a class with no validation examples. I kept `macro_f1_observed_union` as a separate measure because it averages only over labels that appeared in predictions or targets. The optional `--final-test` operation loads a separate test view; I kept test data out of pruning and checkpoint selection.

## Measure hardware cost

```sh
.venv/bin/python research_cli.py benchmark --config configs/benchmark.iwildcam.json --dry-run
```

The example plans three workloads on training images: loading batches, running forward passes and extracting embeddings just before the classification head. To measure them, use `--execute --output PATH` with a new output path. An optional training workload performs optimizer updates. Sample limits and a wall-clock cap bound each benchmark. Timings include decoding, transforms and device transfer where applicable. I did not control the operating system's file cache.

I recorded training setup, selection and method callbacks in the training ledger and evaluation in a separate ledger. When calculating a total, count each interval once, including evaluation if it is part of the comparison. The `max_tensor_bytes` setting estimates prefetched input buffers. Model activations, optimizer state, workers and process memory need separate accounting. To compare runs, keep the data manifest, configuration, device, resolution, seeds and metric denominators together. Exact mid-epoch checkpoint replay requires `num_workers=0`.
