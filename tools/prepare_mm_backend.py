"""Prepare the exact MM inference modules from two locally obtained upstream sources."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'runtime/native/vendor/mm/FLUX-Controlnet-Inpainting'
UPSTREAM_COMMIT = '6ea5d92d82c47cc184f4eb545534226c92cb23da'
DIFFUSERS_SOURCE = 'afe47ff6d33c865af745e28eed4bd8048b66fd52de7c2b3bad37867e826776c9'


def replace_once(data, before, after):
    if data.count(before) != 1:
        raise ValueError('Unexpected FLUX source revision; use commit ' + UPSTREAM_COMMIT)
    return data.replace(before, after)


def attention_module(source):
    if hashlib.sha256(source).hexdigest() != DIFFUSERS_SOURCE:
        raise ValueError('Expected the attention_processor.py source from diffusers 0.30.2')
    text = source.decode('utf-8')
    names = ('apply_rope', 'FluxSingleAttnProcessor2_0', 'FluxAttnProcessor2_0')
    definitions = {node.name: ast.get_source_segment(text, node) for node in ast.parse(text).body
                   if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names}
    # Preserve the upstream copyright/license header and the import block used in the experiment.
    header = text[:text.index('import inspect')]
    imports = '''import inspect
import math
from importlib import import_module
from typing import Callable, List, Optional, Union

import torch
import torch.nn.functional as F
# from diffusers.models.attention_processor import *
from diffusers.models.attention_processor import Attention'''
    return (header + '\n\n\n'.join([imports, *(definitions[n] for n in names)])).encode('utf-8')


def prepare(upstream, attention_source, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Choose a new output directory, or use check.py mm-backend to verify yours')
    expected = json.loads((ROOT / 'configs/mm_backend.json').read_text())
    modules = {'attention_processor.py': attention_module(attention_source.read_bytes())}
    for name in ('controlnet_flux.py', 'transformer_flux.py', 'pipeline_flux_controlnet_inpaint.py'):
        text = (upstream / name).read_text(encoding='utf-8')
        if name == 'controlnet_flux.py':
            line = 'from diffusers.models.controlnet import BaseOutput, zero_module'
            text = replace_once(text, line, '# ' + line + '\nfrom diffusers.models.controlnet import zero_module'
                                '\nfrom diffusers.utils import BaseOutput')
        elif name == 'transformer_flux.py':
            block = ('from diffusers.models.attention_processor import (\n    Attention,\n'
                     '    FluxAttnProcessor2_0,\n    FluxSingleAttnProcessor2_0,\n)')
            text = replace_once(text, block, '\n'.join('# ' + line for line in block.splitlines()) +
                                '\nfrom diffusers.models.attention_processor import Attention'
                                '\nfrom attention_processor import FluxAttnProcessor2_0, FluxSingleAttnProcessor2_0')
        modules[name] = text.replace('\n', '\r\n').encode('utf-8')  # Original checkout's file bytes
    if {n: hashlib.sha256(b).hexdigest() for n, b in modules.items()} != expected:
        raise ValueError('Prepared source differs from the research backend; nothing installed')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / 'backend'
        stage.mkdir()
        for name, data in modules.items():
            (stage / name).write_bytes(data)
        stage.rename(destination)
    print(f'Four original MM modules verified: {destination}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', required=True, type=Path, help='Local AlimamaCreative FLUX-Controlnet-Inpainting checkout')
    parser.add_argument('--attention-source', required=True, type=Path, help='diffusers/models/attention_processor.py from 0.30.2')
    parser.add_argument('--output', type=Path, default=TARGET)
    args = parser.parse_args()
    try:
        prepare(args.upstream, args.attention_source, args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f'{error}\n')
