from pathlib import Path

from .storage import digest, read


def metric_findings(state, diagnostic):
    findings = diagnostic.get('findings') or {}
    if not isinstance(findings, dict):
        raise ValueError('Geometry diagnostic findings must be an object')
    detail = findings.get('_diagnostic_detail')
    if detail is not None:
        directory = Path(state.directory)
        path = directory / 'diagnostics' / diagnostic['id'] / 'sandbox/work/diagnosis.json'
        if (not isinstance(detail, dict) or detail.get('path') != 'work/diagnosis.json'
                or not path.resolve().is_relative_to(directory.resolve())
                or any(parent.is_symlink() for parent in (path, *path.parents)
                    if parent.is_relative_to(directory))
                or not path.is_file() or digest(path) != detail.get('sha256')):
            raise ValueError('Geometry diagnostic detail unavailable or changed; remeasure current artifact')
        findings = read(path)
    if not isinstance(findings, dict):
        raise ValueError('Geometry diagnostic detail must be an object')
    metrics = findings.get('geometry_metrics', [])
    if not isinstance(metrics, list) or any(not isinstance(metric, dict) for metric in metrics):
        raise ValueError('Geometry metrics must be a list of measured objects, not a summary or preview')
    return findings
