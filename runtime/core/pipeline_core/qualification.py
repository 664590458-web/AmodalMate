import ast
from pathlib import Path
import shutil
import time

from .baseline import AUDIT, WORKSPACE
from .releases import REQUIRED_GATES, ReleaseStore
from .storage import digest, object_hash, read, save, verify_files


REQUIRED_SUITES = ('recovery_baseline', 'recovery_core', 'core_unit', 'unchanged_contracts',
    'context_core', 'controller_core', 'batch_core', 'runtime_replay', 'cpu_integration', 'live_trace',
    'publication_core', 'geometry_review_core', 'transport_core')


def structure(package):
    package = Path(package)
    issues = []
    for path in sorted(package.glob('*.py')):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                if name in ('super', 'patch', 'patch.object', 'setattr') or 'spec_from_file_location' in name:
                    issues.append(dict(path=path.name, line=node.lineno, call=name))
            if isinstance(node, ast.ClassDef) and node.name in ('Controller', 'GeometryBackend', 'State') and node.bases:
                issues.append(dict(path=path.name, line=node.lineno, bases=[ast.unparse(base) for base in node.bases]))
        report_scripts = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
            and isinstance(node.value, str) and 'reports/' in node.value and node.value.endswith('.py')]
        if path.name not in ('baseline.py', 'validate.py', 'qualification.py', 'rollout.py') and report_scripts:
            issues.append(dict(path=path.name, historical_execution_reference=True))
    return dict(passed=not issues, issues=issues,
        controller_inheritance=False, runtime_function_replacement=False,
        reused_legacy_components=['immutable prompts/policies and pure helpers',
            'existing geometry worker protocol', 'shared resident pool protocol', 'provider route/session protocol'],
        complete_legacy_controller_instantiated=False)


def qualify(audit=AUDIT, package=WORKSPACE / 'runtime/core/pipeline_core'):
    audit, package = Path(audit), Path(package)
    regression = read(audit / 'regression.json')
    suites = {row['name']: row for row in regression['suites']}
    if not regression['passed'] or any(name not in suites or suites[name]['returncode'] != 0
            or suites[name]['tests'] < 1 for name in REQUIRED_SUITES):
        raise ValueError('All scoped behavior/regression suites must pass on this exact candidate')
    verify_files(regression['candidate_sources'])
    expected = {str(path): digest(path) for path in package.rglob('*.py')}
    if expected != regression['candidate_sources']:
        raise ValueError('Candidate source set changed after regression')
    structural = structure(package)
    if not structural['passed']:
        raise ValueError('Structural consolidation gate failed: ' + str(structural['issues']))
    restoration = read(audit / 'restore_drill.json')
    if not restoration.get('passed') or not restoration.get('full_restore_and_startup_drill_completed'):
        raise ValueError('Source restoration and startup rehearsal is incomplete')
    verify_files(restoration['candidate_sources'])
    baseline = read(audit / 'baseline.json')['source_files']
    entrypoints = read(audit / 'entrypoint_baseline.json')['source_files']
    verify_files(dict(baseline, **entrypoints))
    references = {str(audit / name): digest(audit / name) for name in
        ('regression.json', 'restore_drill.json', 'baseline.json', 'entrypoint_baseline.json')}
    for name in REQUIRED_SUITES:
        report, log = audit / (name + '.json'), audit / (name + '.log')
        if read(report) != suites[name] or digest(log) != suites[name]['log_sha256']:
            raise ValueError('Test report was replaced after qualification: ' + name)
        references[str(report)] = digest(report)
        references[str(log)] = digest(log)
    return dict(version='one_time_core_qualification_v1', at=time.time(), candidate_sources=expected,
        candidate_version=object_hash(expected), reports=references, structure=structural,
        gates={name: True for name in REQUIRED_GATES},
        source_baseline=dict(baseline, **entrypoints), live_full_pipeline_trial_passed=False,
        limitations=['CPU/full-message fixtures and restored startup passed; live MM/TRELLIS trial is still required.',
            'Preaccepted synthetic upstream geometry is not a real-case quality pass.'])


def stage_qualified(audit=AUDIT, package=WORKSPACE / 'runtime/core/pipeline_core', store=None):
    audit, package = Path(audit), Path(package)
    record = qualify(audit, package)
    store = store or ReleaseStore(WORKSPACE / 'work/releases')
    payload = audit / 'candidate_payloads' / record['candidate_version']
    if payload.exists():
        raise ValueError('Candidate payload already exists; verify it rather than overwrite')
    shutil.copytree(package, payload / 'pipeline_core', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name, checksum in record['candidate_sources'].items():
        if digest(payload / 'pipeline_core' / Path(name).relative_to(package)) != checksum:
            raise ValueError('Candidate changed while staging')
    save(payload / 'qualification.json', record)
    identity = store.stage(payload, record['source_baseline'], record['gates'])
    save(audit / 'qualified_release.json', dict(release=identity,
        release_root=str(store.directory / 'versions' / identity), qualification=record,
        production_migrated=False, live_canary_started=False))
    return store.directory / 'versions' / identity
