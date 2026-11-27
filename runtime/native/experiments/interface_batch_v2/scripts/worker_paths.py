"""Filesystem boundaries shared by the native geometry workers after relocation."""
import os
from pathlib import Path

NATIVE_ROOT = Path(__file__).resolve().parents[3]
CHECKOUT = NATIVE_ROOT.parents[1]
EXPERIMENTS = NATIVE_ROOT / 'experiments'


def private_roots():
    """Resolve these before installing open hooks. The native code tree is not raw CAD."""
    roots = [CHECKOUT / 'data', CHECKOUT / 'analysis', CHECKOUT / 'experiments',
             CHECKOUT / 'work/reports', Path.home() / '.codex', Path.home() / '.ssh']
    raw = os.environ.get('AMODAL_MATE_DATA_DIR')
    if raw:
        if not Path(raw).is_absolute():
            raise ValueError('AMODAL_MATE_DATA_DIR must be an absolute path')
        roots.append(Path(raw))
    return tuple(p.resolve() for p in roots)


def private_file(path, roots):
    return ('.codex' in path.parts or '.ssh' in path.parts
            or path.name == '.env' or path.name.startswith('.env.')
            or any(path.is_relative_to(p) for p in roots))


def outside_workspace(path, *allowed):
    return path != Path(os.devnull) and not any(p is not None and path.is_relative_to(p) for p in allowed)
