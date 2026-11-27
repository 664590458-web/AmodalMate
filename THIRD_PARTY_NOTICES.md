# Third-party notices

## MM image completion

The image-completion integration uses code from [Multi-Agent-Amodal](https://github.com/fanhongxing/Multi-Agent-Amodal/tree/0fbcdccecad365725cd39f0f0ecdbd6c07ebbdf7) by Hongxing Fan et al. (ACM Multimedia 2025). The [upstream MIT license](licenses/Multi-Agent-Amodal-LICENSE.txt) is reproduced in full.

Within `runtime/native/vendor/mm/`, `multi_agent/__init__.py`, `multi_agent/utils/__init__.py` and `multi_agent/utils/mask_adapter.py` match that upstream revision. `api_server_flux_inpainting.py` is an experiment-specific version of the upstream loader; among other differences, it configures model paths and handles image/mask sizing differently. `multi_agent/utils/inpaint_inputs.py` is an experiment-side helper that is not found at that path in the cited revision. The upstream notice identifies the upstream code, not the authorship of local differences.

This third-party license is not a project-wide license for AmodalMate. Dataset files, private experiment memory and model checkpoints are not distributed here. See [resources](docs/resources.md) for the external assets and their publishers.
