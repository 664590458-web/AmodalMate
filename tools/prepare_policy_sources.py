"""Install the two hash inputs used by the original recovery policies, without executing them."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
OPS = ROOT / 'runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1/ops'
# Git blob IDs locate the bytes; the SHA-256 values identify them in the experiment spec.
SOURCES = {
    'continue_after_mm_fix_v1.py': ('32944fc4a95ec908b4d2baacfe57a41cc873a419',
                                    '56f9e37062a6a1260ffbc9be59ba4af1cc9160227e642f8dcdfa7c16fd91eef1'),
    'continue_legacy_runtime_v1.py': ('6c8eefdee70613879676ba5aaff5ca0bb6bc25ab',
                                      '6dd5fcbf3473b8543e3e2c0ba171ac94a89c72c701ef96c474263f29083cfb90'),
}


def read_regular(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f'Missing or not a regular file: {path.name}')
    return path.read_bytes()


def check_digest(data, name, checksum):
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f'Unexpected SHA-256 for {name}; do not substitute a newer script')


def check(destination=OPS):
    for name, (_, checksum) in SOURCES.items():
        check_digest(read_regular(destination / name), name, checksum)


def read_blob(repo, oid):
    # May read from a local clone, but must not fetch a missing object (e.g. a partial clone).
    env = {'PATH': os.environ.get('PATH', os.defpath), 'GIT_ALLOW_PROTOCOL': '',
           'GIT_NO_LAZY_FETCH': '1', 'GIT_NO_REPLACE_OBJECTS': '1', 'GIT_TERMINAL_PROMPT': '0',
           'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': os.devnull}
    proc = subprocess.run(['git', '-C', str(repo), 'cat-file', 'blob', oid], env=env,
                          capture_output=True, timeout=20)
    if proc.returncode:
        raise ValueError(f'Blob {oid} is unavailable locally. Obtain the exact source from the maintainers.')
    return proc.stdout


def install(*, source_dir=None, git_repo=None, destination=OPS):
    if (source_dir is None) == (git_repo is None):
        raise ValueError('Supply either a local source directory or a local Git repository')
    if not destination.is_dir() or destination.resolve() != destination.absolute():
        raise ValueError('The expected controller ops directory must exist and must not be redirected')
    # Check the complete input pair and any installed files before writing either one.
    missing = {}
    for name, (oid, checksum) in SOURCES.items():
        data = read_blob(git_repo, oid) if git_repo is not None else read_regular(source_dir / name)
        check_digest(data, name, checksum)
        target = destination / name
        if target.exists() or target.is_symlink():
            check_digest(read_regular(target), name, checksum)
        else:
            missing[name] = data
    if missing:
        with tempfile.TemporaryDirectory(dir=destination, prefix='.policy-source-') as tmp:
            for name, data in missing.items():
                staged = Path(tmp) / name
                staged.write_bytes(data)
                staged.chmod(0o444)
            for name in missing:
                try:
                    os.link(Path(tmp) / name, destination / name)  # atomic, never clobber
                except FileExistsError:
                    check_digest(read_regular(destination / name), name, SOURCES[name][1])
    check(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--from-dir', type=Path, help='Directory containing the two original named files')
    group.add_argument('--from-git', type=Path, help='Local research clone containing the two original blobs')
    args = parser.parse_args()
    try:
        install(source_dir=args.from_dir, git_repo=args.from_git)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(2, f'{error}\n')
    print('Two original policy source files verified and installed. No code was executed or case authorized.')
