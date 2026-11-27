"""Prepare the starting memory for a new case, without starting inference."""
import argparse
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime/core'))
from pipeline_core import evaluation_memory as memory
from pipeline_core.layout import NATIVE
from pipeline_core.storage import digest, read, save

sys.path.insert(0, str(NATIVE))
import compact_memory_store_v1 as store


def prepare(output, initial_library=None, *, starter=False):
    if starter and initial_library is not None:
        raise ValueError('Choose either the bundled starter or an external library')
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Choose an unused memory directory: {output}')
    output = output.resolve()
    if initial_library is not None:
        bundle = initial_library.resolve(strict=True)
        if output.is_relative_to(bundle):
            raise ValueError('Keep the case memory separate from the supplied library')
        snapshot, manifest = bundle / 'snapshot', bundle / 'manifest.json'
        if snapshot.is_symlink() or manifest.is_symlink():
            raise ValueError('Expected regular snapshot and manifest inside the supplied bundle')
        seed = memory.binding(snapshot, manifest)

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / 'case-memory'
        stage.mkdir()
        snapshot = stage / 'snapshot'
        if initial_library is None:
            library = store.Library(Path(tmp) / 'empty')
            library.initialize()
            if starter:
                catalog = read(ROOT / 'configs/starter_memory.json')
                fields = {'owner', 'stages', 'record_kind', 'tags', 'description', 'conditions', 'procedure', 'exclusions'}
                if catalog['version'] != 1 or not catalog['methods']:
                    raise ValueError('Invalid starter catalog')
                for entry in catalog['methods']:
                    if set(entry) != fields or entry['record_kind'] != 'method':
                        raise ValueError('Expected a text-only starter method')
                    library.remember(entry['owner'], entry, {})
            identity = store.snapshot_from(library, snapshot)
        else:
            identity = memory.copy_initial_snapshot(seed, snapshot)
        store.verify_snapshot(snapshot, identity)
        count = len(read(snapshot / 'base/index.json')['entries'])
        if initial_library is not None and count != read(seed['manifest'])['methods']:
            raise ValueError('Method count differs from supplied manifest')
        files = {p.relative_to(snapshot).as_posix(): digest(p)
                 for p in sorted(snapshot.rglob('*')) if p.is_file()}
        manifest = stage / 'manifest.json'
        save(manifest, dict(files=files, methods=count, snapshot=identity))
        policy = memory.binding(snapshot, manifest)
        memory.verify_source({memory.POLICY: policy})
        policy.update(snapshot_root=str(output / 'snapshot'), manifest=str(output / 'manifest.json'))
        save(stage / 'memory_policy.json', {memory.POLICY: policy})
        stage.rename(output)
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory, outside the prediction inputs')
    seed = parser.add_mutually_exclusive_group()
    seed.add_argument('--starter', action='store_true', help='Use the bundled text-only starter methods')
    seed.add_argument('--initial-library', type=Path, help='Trusted directory with snapshot/ and manifest.json; omit to start empty')
    args = parser.parse_args()
    try:
        count = prepare(args.output, args.initial_library, starter=args.starter)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f'{error}\n')
    print(f'{count} initial methods; new-case policy: {args.output / "memory_policy.json"}')
