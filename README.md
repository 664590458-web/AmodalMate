# AmodalMate: Amodal 3D Completion for Assembly via Mating-Guided Interface Repair

Hongxing Fan, Zhe Huang, Xiaofan Wang, Chaoyan Hu, Lu Sheng

AmodalMate reconstructs an occluded mechanical part from an image and fits it to a complete mating part without access to the annotated pose. Four agents handle image completion, mesh reconstruction, assembly and independent review.

## Code

| Part of the method | Source |
| --- | --- |
| Four-agent workflow | [Role instructions](runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1/workflow_context_v1.py) · [Controller loop](runtime/core/pipeline_core/execution_loop.py) |
| Image completion | [MM prompt builder](runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1/mm_prompting.py) · [Inpainting](runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/generation.py#L9) |
| 3D reconstruction | [TRELLIS generation](runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/generation.py#L50) · [Solid preparation](runtime/core/pipeline_core/solid_preparation.py) |
| Mating-guided assembly | [Interface repair review](runtime/core/pipeline_core/staged_repair.py) · [Pose search](runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1/assembly_compute_v1.py#L159) · [Final visual review](runtime/core/pipeline_core/assembly_display.py) |

To run the code, follow [installation](#installation) and [inference](#run-the-included-assembly-example) below.

## Installation

Use a writable checkout on Linux x86-64, Python 3.10, Git, `bwrap` (bubblewrap), a C++ compiler, and the CUDA 12.4 development toolkit (`nvcc`). The full pipeline needs CUDA. Each assigned GPU must have at least 39,000 MiB of memory. Solid mesh processing also uses host RAM; its worker limit is 128 GiB. Run the commands below in Bash from the repository root.

### 1. Controller

```bash
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r environments/cpu.txt -r environments/controller.txt -r environments/plotting.txt
python -m pip install --no-deps --target runtime/native/vendor/python \
  manifold3d==3.2.1 embreex==2.17.7.post7 shapely==2.1.2
python -m pip install --no-deps --target runtime/native/experiments/interface_batch_v2/repair_vendor \
  -r environments/solid.txt
python -m pip download --only-binary=:all: --no-deps rtree==1.4.1 -d work/wheels
```

### 2. GPU workers

MM and TRELLIS use different PyTorch builds. Keep the controller environment active and use each worker's Python explicitly:

```bash
python3.10 -m venv .venv-mm
MM="$PWD/.venv-mm/bin/python"
"$MM" -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
"$MM" -m pip install -r environments/mm.txt

mkdir -p work/src
git clone https://github.com/alimama-creative/FLUX-Controlnet-Inpainting work/src/flux
git -C work/src/flux checkout 6ea5d92d82c47cc184f4eb545534226c92cb23da
attention=$("$MM" -c 'from importlib.metadata import distribution; print(distribution("diffusers").locate_file("diffusers/models/attention_processor.py"))')
python tools/prepare_mm_backend.py --upstream work/src/flux --attention-source "$attention"
```

For TRELLIS, make sure `nvcc --version` reports CUDA 12.4. Build the extensions against the worker's installed PyTorch:

```bash
python3.10 -m venv .venv-trellis
(
  set -e
  . .venv-trellis/bin/activate
  python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  python -m pip install -r environments/trellis.txt 'setuptools>=64' wheel packaging psutil
  python -m pip install --no-build-isolation flash-attn==2.7.3
  python -m pip install --no-build-isolation \
    git+https://github.com/JeffreyXiang/CuMesh.git@12289e1062f0603f2f0d0771b02e1395d247f26f \
    git+https://github.com/JeffreyXiang/FlexGEMM.git@6dd94a859c26ee8246888502eada3dd8ad85532e \
    git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae
  git clone https://github.com/microsoft/TRELLIS.2 work/src/TRELLIS.2
  git -C work/src/TRELLIS.2 checkout 75fbf0183001ed9876c8dbb35de6b68552ee08bd
  git -C work/src/TRELLIS.2 submodule update --init --recursive
  python -m pip install --no-build-isolation --no-deps work/src/TRELLIS.2/o-voxel
  mkdir -p runtime/native/vendor/trellis2
  cp -r work/src/TRELLIS.2/trellis2 runtime/native/vendor/trellis2/
)
```

### 3. Data and weights

Download the [Fusion 360 Gallery raw joint archive](https://fusion-360-gallery-dataset.s3.us-west-2.amazonaws.com/assembly/j1.0.0/j1.0.0.7z) and extract it. Obtain weights from the following publishers under their access terms:

| Worker | What to download |
| --- | --- |
| MM | The full [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [ControlNet Inpainting](https://huggingface.co/alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta) snapshots, in separate directories. |
| TRELLIS | From [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B), save `pipeline.json` as `official_pipeline.json` at the weights root and the four shape/flow checkpoint pairs under `trellis2/ckpts/`. From [TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large), put the `ss_dec_conv3d_16l8_fp16` pair under `trellis1/ckpts/` at the same root. |
| DINO | [DINOv3 ViT-L/16](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m): `config.json` and `model.safetensors`. |

Set your local paths and assign a GPU index to each worker. The example below shares GPU 0: MM and TRELLIS load on demand and release the device after each generation. Assign different indices to keep the models resident on separate GPUs. The assembly command and all four agents are the same in either case. This local file is shared by the two terminals; **do not put API credentials in it**. The [file list](docs/resources.md#weight-manifests) gives the exact checkpoint names.

```bash
cat > work/paths.sh <<'PATHS'
export AMODAL_MATE_MM_PYTHON="$PWD/.venv-mm/bin/python"
export AMODAL_MATE_TRELLIS_PYTHON="$PWD/.venv-trellis/bin/python"
export AMODAL_MATE_DATA_DIR=/path/to/j1.0.0/joint
export FLUX_MODEL_PATH=/path/to/FLUX.1-dev
export FLUX_CONTROLNET_PATH=/path/to/ControlNet-Inpainting
export AMODAL_MATE_TRELLIS_DIR=/path/to/trellis-weights
export AMODAL_MATE_DINO_DIR=/path/to/dinov3
export AMODAL_MATE_MM_DEVICE=0
export AMODAL_MATE_TRELLIS_DEVICE=0
PATHS
. work/paths.sh
```

## Run the included assembly example

**Terminal 1 — prepare the task and start the workers.** Preparation checks the example inputs and creates a fresh workspace. The default experience library is empty; add `--starter` to `prepare_run.py` to load the [four starter notes](configs/starter_memory.json).

```bash
python -B tools/prepare_run.py --data "$AMODAL_MATE_DATA_DIR" --rtree-wheel work/wheels/rtree-1.4.1-*.whl
python -B tools/run_single_case.py work/cases/example_15918_v1/task.json --serve-workers
```

**Terminal 2 — start the controller.** Open a second shell in the same repository root. Use your provider's HTTPS base URL (without `/responses`) and enter the key only in this terminal. Choose any model your provider serves through the streaming Responses API with image inputs and tool calls. This selects the controller model for all four agents; it does not change the local MM or TRELLIS weights.

```bash
. .venv/bin/activate
. work/paths.sh
read -rp 'Controller API base URL: ' AMODAL_MATE_BASE_URL
read -rsp 'Controller API key: ' AMODAL_MATE_API_KEY; echo
read -rp 'Controller model ID [gpt-6-astra]: ' model_id
export AMODAL_MATE_MODEL="${model_id:-gpt-6-astra}"
export AMODAL_MATE_BASE_URL AMODAL_MATE_API_KEY
TASK=work/cases/example_15918_v1/task.json
python -B tools/run_single_case.py "$TASK"   # preflight only; no model requests
```

After preflight passes, check the [request and token limits](configs/example_defaults.json). Run the following **only when ready to start paid inference**:

```bash
python -B tools/run_single_case.py "$TASK" --send
```

After the controller exits, stop the workers in Terminal 1. The `run` field in `task.json` gives the run directory. For a completed run, its `delivery/manifest.json` identifies the accepted `assembly.glb`; intermediate attempts may also contain meshes. See [troubleshooting](docs/troubleshooting.md) if a run stops early.

## Acknowledgments

Our image-completion stage builds on [Multi-Agent-Amodal](https://github.com/fanhongxing/Multi-Agent-Amodal/tree/0fbcdccecad365725cd39f0f0ecdbd6c07ebbdf7) (Fan et al., ACM Multimedia 2025). See [third-party notices](THIRD_PARTY_NOTICES.md) for the adapted files and upstream license.

## License

AmodalMate's own code is released under the [MIT License](LICENSE). Third-party code, data and model weights retain their respective licenses.
