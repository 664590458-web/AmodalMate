import argparse
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import ROLES, digest, frozen_runtime, read, save
from knowledge.store import Library, initialize


def protected_files():
    paths = set((ROOT / 'memory').glob('*/catalog.json'))
    paths.update((ROOT / 'memory').glob('*/learned/*/*'))
    for name in ('state.json', 'spec.json', 'release.json', 'inputs.json'):
        paths.update((ROOT / 'runs').glob('*/' + name))
    paths.update(Path(path) for path in frozen_runtime() if not Path(path).is_relative_to(ROOT))
    return {str(path): digest(path) for path in sorted(paths) if path.is_file()}


def preview():
    with tempfile.TemporaryDirectory(prefix='memory_preview_', dir=ROOT) as directory:
        root = Path(directory)
        for role in ROLES:
            shutil.copytree(ROOT / 'memory' / role, root / role,
                ignore=shutil.ignore_patterns('queries', 'retrieval_usage.json'))
        report = initialize(root)
        return dict(report, mode='dry_run', temporary_source_paths=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--rebuild-index', action='store_true')
    args = parser.parse_args()
    destination = ROOT / 'reports/memory_structure_v1'
    before = protected_files()
    if args.rebuild_index:
        if args.apply:
            raise ValueError('Rebuild and migration are separate actions')
        print('Rebuilt current v1 memory index:', Library(ROOT / 'memory').rebuild())
        return
    if args.apply:
        if not (destination / 'migration_preview.json').exists():
            raise ValueError('Generate and review migration preview before applying')
        for name, checksum in read(destination / 'migration_preview.json')['source_hashes'].items():
            path = Path(name[5:]) if name.startswith('code:') else ROOT / 'memory' / name
            if digest(path) != checksum:
                raise ValueError('Migration preview is stale; inspect the changed sources first')
        report = initialize(ROOT / 'memory')
        save(destination / 'migration.json', report)
        index = Library(ROOT / 'memory').index()
        summary = dict(workflow='v1', methods=len(index['entries']), cases=len(index['cases']),
            roles={role: len(index['postings']['owner'].get(role, [])) for role in ROLES},
            typed_links=sum(len(row['links']) for row in index['entries'].values()),
            pending_classification=[row['ref'] for row in index['entries'].values() if row['classification'] == 'pending'])
        save(destination / 'inventory.json', summary)
    else:
        report = preview()
        save(destination / 'migration_preview.json', report)
    after = protected_files()
    if before != after:
        raise ValueError('Protected original files changed during memory migration')
    save(destination / ('apply_audit.json' if args.apply else 'preview_audit.json'),
        dict(files=before, unchanged=True, scope='Legacy memory files, run control records and external controller dependencies; not a rehash of all geometry artifacts.',
            Astra_calls=0, GPU_calls=0, old_runs_resumed=False))
    print('Applied' if args.apply else 'Previewed', report['source_count'], 'records; protected files unchanged:', len(before))


if __name__ == '__main__':
    main()
