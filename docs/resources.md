# Data and weights

## Input example

Download the raw `j1.0.0.7z` archive from the [Fusion 360 Gallery assembly dataset](https://github.com/AutodeskAILab/Fusion360GalleryDataset); the [raw archive](https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/assembly/j1.0.0/j1.0.0.7z) used here has SHA-256 `001616cbaf684ced4ddb962280435d1a30351dfd3fe217bfa0b9b4fc720a3c59`. Pass the extracted `joint` directory to the preparer. It must contain the joint JSON (`joint_set_15918.json`) and the matching body files listed in the [example configuration](../configs/example_case.json). The preprocessed pickle archive is not needed. See the [dataset terms](https://github.com/AutodeskAILab/Fusion360GalleryDataset/blob/master/LICENSE.md). No data license is granted by this repository.

### Optional CPU input check

To prepare and inspect the example inputs without GPUs or credentials, run the following from the repository root on Linux. Skip this step for full inference: the task setup prepares its own inputs.

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r environments/cpu.txt
python tools/prepare_case.py --data /path/to/j1.0.0/joint --output work/15918
python tools/check.py inputs work/15918
```

## Weight manifests

- [TRELLIS and DINO](../configs/geometry_weights.json): paths are relative to `AMODAL_MATE_TRELLIS_DIR` and `AMODAL_MATE_DINO_DIR`.
- [FLUX and ControlNet](../configs/mm_weights.json): paths are relative to `FLUX_MODEL_PATH` and `FLUX_CONTROLNET_PATH`. The reference FLUX revision is `3de623fc3c33e44ffbe2bad470d0f45bccf2eb21`; the ControlNet files are identified by checksum.
- [MM backend](../configs/mm_backend.json): checksums for the four local modules prepared from AlimamaCreative's FLUX source and Diffusers 0.30.2.

### Optional: diagnose loading errors

If a worker cannot load its model, run the relevant check from the repository root after setting the paths in the [README](../README.md#installation). These commands compare local files against the manifests without loading a model; you can skip them during normal setup.

```bash
python tools/check.py mm-weights        # FLUX and ControlNet checkpoints
python tools/check.py geometry-weights  # TRELLIS and DINO checkpoints
python tools/check.py mm-backend        # MM source modules, not weights
```

Data and checkpoint licenses are separate from the code license.
