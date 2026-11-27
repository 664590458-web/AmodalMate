import hashlib
import json
from pathlib import Path


POLICY = 'engineering_guard_v1'


def authorized_workspace(root):
    root = Path(root)
    if root != root.resolve() or len(root.parents) < 5:
        return None
    case, cases, workspace, attempt, attempts = (root, *list(root.parents)[:4])
    if cases.name != 'cases' or workspace.name != 'workspace' or attempts.name not in ('attempts', 'diagnostics'):
        return None
    run = attempts.parent
    spec_file = run / 'spec.json'
    if spec_file.is_symlink() or not spec_file.is_file():
        return None
    spec = json.loads(spec_file.read_text())
    binding = spec.get(POLICY, {})
    checksum = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if (binding.get('version') != POLICY or binding.get('workspace_guard_sha256') != checksum
            or spec.get('case_id') != case.name):
        return None
    for filename in ('worker_job.json', 'inspection_job.json', 'diagnostic_job.json'):
        job = attempt / filename
        if job.is_file() and not job.is_symlink():
            payload = json.loads(job.read_text())
            if payload.get('root') == str(root) and payload.get('stage') in (
                    'mm', 'trellis', 'cleanup', 'scale', 'solid', 'candidates', 'repair', 'assembly'):
                return root
    return None


def forbidden_path(path, forbidden, workspace, experiments):
    path = Path(path).resolve()
    for denied in forbidden:
        denied = Path(denied).resolve()
        if path == denied or path.is_relative_to(denied):
            if denied == experiments and workspace is not None and path.is_relative_to(workspace):
                continue
            return True
    return False
