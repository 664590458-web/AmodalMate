from contextlib import contextmanager
import copy
import fcntl
from pathlib import Path
from unittest.mock import patch

from common import HERE, digest, manifest, object_hash, read, save
import acceptance_reuse_compute_v1 as reuse


BASE_PREFLIGHT = reuse.preflight
SOURCES = ('stability_preflight_v1.py', 'authored_acceptance_executor_v1.py',
    'authored_acceptance_contract_v1.py', 'acceptance_reuse_compute_v1.py',
    'acceptance_timeout_recovery_v1.py', 'adapters.py')


def binding(root, proposals, definition, code, run):
    return dict(inputs=reuse.compute.input_basis(root), all_inputs=manifest(root / 'inputs'),
        proposals=proposals, definition=definition, code_sha256=object_hash(code),
        spec_sha256=digest(run / 'spec.json'), sources={name: digest(HERE / name) for name in SOURCES})


def cached_preflight(root, proposals, definition, code, directory, run, **kwargs):
    root, directory, run = Path(root), Path(directory), Path(run)
    expected = binding(root, proposals, definition, code, run)
    cache = run / 'attempts/.acceptance_preflight_cache'
    key = object_hash(expected)
    entry = cache / (key + '.json')
    try:
        cache.mkdir(parents=True, exist_ok=True)
        lock_stream = (cache / (key + '.lock')).open('a')
    except OSError:
        return BASE_PREFLIGHT(root, proposals, definition, code, directory, **kwargs)
    with lock_stream as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if entry.exists() and not entry.is_symlink():
            try:
                record = read(entry)
                valid = (record['binding'] == expected and record['report_sha256'] == object_hash(record['report'])
                    and record['report'].get('geometry_acceptance') is False
                    and record['report'].get('passed') is True)
            except (ValueError, KeyError, TypeError, OSError):
                valid = False
            if valid:
                directory.mkdir(parents=True, exist_ok=True)
                report = copy.deepcopy(record['report'])
                report.update(cache_hit=True, cache_key=key, execution_count=0,
                    new_geometric_evidence=False, current_assembly_acceptance_still_required=True)
                save(directory / 'report.json', report)
                return
        BASE_PREFLIGHT(root, proposals, definition, code, directory, **kwargs)
        report = read(directory / 'report.json')
        if binding(root, proposals, definition, code, run) != expected:
            raise ValueError('Acceptance inputs/code changed during preflight; do not cache or certify')
        report.update(cache_hit=False, cache_key=key, new_geometric_evidence=False,
            current_assembly_acceptance_still_required=True)
        save(directory / 'report.json', report)
        if report.get('passed') is True and report.get('geometry_acceptance') is False:
            temporary = cache / (key + '.tmp')
            try:
                save(temporary, dict(binding=expected, report=report, report_sha256=object_hash(report)))
                temporary.replace(entry)
            except OSError as error:
                report['cache_write_error'] = str(error)[:500]
                save(directory / 'report.json', report)


@contextmanager
def scope(run):
    def preflight(root, proposals, definition, code, directory, **kwargs):
        return cached_preflight(root, proposals, definition, code, directory, run, **kwargs)
    with patch.object(reuse, 'preflight', preflight):
        yield
