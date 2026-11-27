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

## Installation

From a writable checkout on Linux x86-64, use Python 3.10, Git, `bwrap` (bubblewrap), a C++ compiler, `nvidia-smi` and the CUDA 12.4 development toolkit (`nvcc`). Each assigned GPU needs at least 39,000 MiB of memory. Solidification also uses host RAM; its worker limit is 128 GiB.

1. Extract the [Fusion 360 Gallery joint data](docs/resources.md#input-example) and download the [model weights](docs/resources.md#model-downloads) from their publishers. The installer does not download gated assets.
2. Copy the configuration template without overwriting an existing one:

   ```bash
   cp -n .env.example .env
   ```

3. In `.env`, set the absolute data and model paths, the GPU indices, and your controller API base URL (without `/responses`). Use the same GPU index for MM and TRELLIS to release each model after use, or different indices to keep both resident. Set `AMODAL_MATE_MODEL` to a model your provider serves with streaming Responses, images and tool calls. Leave the API key blank to enter it at launch, or export `AMODAL_MATE_API_KEY` in the controller shell.

## Run the included assembly example

From the repository root, run:

```bash
python3.10 main.py --send
```

On first use this installs the [pinned dependencies](tools/install.py), prepares the example, starts the workers, runs preflight and launches all four agents in one terminal. **`--send` authorizes paid controller requests** under the [configured limits](configs/example_defaults.json). The default memory is empty; append `--starter` to use the [four starter notes](configs/starter_memory.json). After an accepted run, the command prints the path to the delivery manifest listing the final `assembly.glb`.

To install without preparing a task or calling the API, use `python3.10 main.py --install-only`. A subsequent launch reuses the installation. The launcher does not overwrite or replay a previous task. See [troubleshooting](docs/troubleshooting.md) if installation or inference stops.

## Acknowledgments

Our image-completion stage builds on [Multi-Agent-Amodal](https://github.com/fanhongxing/Multi-Agent-Amodal/tree/0fbcdccecad365725cd39f0f0ecdbd6c07ebbdf7) (Fan et al., ACM Multimedia 2025). See [third-party notices](THIRD_PARTY_NOTICES.md) for the adapted files and upstream license.

## License

AmodalMate's own code is released under the [MIT License](LICENSE). Third-party code, data and model weights retain their respective licenses.
