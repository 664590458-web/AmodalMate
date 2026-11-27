"""Offline checks. Subcommands do not import torch, open a socket or dispatch a case."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

from prepare_case import EXAMPLE, ROOT, verify_inputs

CORE = ROOT / 'runtime/core'
NATIVE = ROOT / 'runtime/native'
ROLES = ('mm', 'trellis', 'assembly', 'global')


def check_code():
    sys.path.insert(0, str(CORE))
    from pipeline_core import assembly_display, schema
    from pipeline_core.layout import NATIVE as roles_dir
    tree = ast.parse((roles_dir / 'workflow_context_v1.py').read_text())
    prompts = next(n.value for n in tree.body if isinstance(n, ast.Assign) and
                   any(isinstance(v, ast.Name) and v.id == 'ROLE_INSTRUCTIONS' for v in n.targets))
    if tuple(schema.ROLES) != ROLES or {k.value for k in prompts.keys} != set(ROLES):
        raise ValueError('Role schemas or prompt definitions are missing')
    assembly_display.binding()
    print('Four role definitions and assembly review policy found. No inference was run.')


def check_hashes(directory, manifest):
    for name, expected in manifest.items():
        path = directory / name
        if not path.is_file():
            raise ValueError(f'Missing asset: {name}')
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(4 * 1024 ** 2), b''):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f'Asset hash differs: {name}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('code')
    sub.add_parser('inputs').add_argument('directory', type=Path)
    sub.add_parser('geometry-weights', help='Hash local TRELLIS and DINO assets; no download')
    sub.add_parser('mm-weights', help='Hash the local FLUX and ControlNet files; no download')
    memory = sub.add_parser('memory', help='Verify an externally provided original evaluation snapshot')
    memory.add_argument('--snapshot', type=Path, required=True)
    memory.add_argument('--manifest', type=Path, required=True)
    sub.add_parser('policy-sources', help='Verify the two external files read by the recovery policies')
    sub.add_parser('mm-backend', help='Hash separately supplied custom FLUX Python sources')
    args = parser.parse_args(argv)
    if args.command == 'code':
        check_code()
    elif args.command == 'inputs':
        verify_inputs(args.directory, json.loads(EXAMPLE.read_text()))
        print('All ten prediction input checksums match.')
    elif args.command == 'policy-sources':
        from prepare_policy_sources import check as check_policy_sources
        check_policy_sources()
        print('Both original recovery-policy sources match; no inference or dispatch was run.')
    elif args.command == 'memory':
        sys.path.insert(0, str(CORE))
        from pipeline_core import evaluation_memory
        expected = json.loads((ROOT / 'configs/method.json').read_text())['evaluation_memory_manifest_sha256']
        policy = evaluation_memory.binding(args.snapshot, args.manifest)
        if policy['manifest_sha256'] != expected:
            raise ValueError('Not the frozen experiment memory manifest')
        evaluation_memory.verify_source({evaluation_memory.POLICY: policy})
        print('Original memory snapshot verified. No memory was copied or published.')
    elif args.command in ('geometry-weights', 'mm-weights'):
        manifest = 'geometry_weights.json' if args.command == 'geometry-weights' else 'mm_weights.json'
        for var, hashes in json.loads((ROOT / 'configs' / manifest).read_text()).items():
            if not os.environ.get(var) or not Path(os.environ[var]).is_absolute():
                raise ValueError(f'Set {var} to the absolute local weights directory')
            check_hashes(Path(os.environ[var]), hashes)
        print(f'{args.command}: all listed assets match the recorded SHA-256 values.')
    else:
        check_hashes(NATIVE / 'vendor/mm/FLUX-Controlnet-Inpainting',
                     json.loads((ROOT / 'configs/mm_backend.json').read_text()))
        print('Four custom FLUX modules match.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
