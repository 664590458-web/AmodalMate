from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
from pathlib import Path

from common import digest, read, save
from stability_runtime_v1 import POLICY, verify_binding
import stability_reliability_v1 as previous
import stability_mm_colors_v1
import stability_preflight_v1
import stability_solid_v1


def validate(settings):
    directory, root, job = (Path(settings[name]) for name in ('run_directory', 'root', 'job'))
    if any(path != path.resolve() for path in (directory, root, job)):
        raise PermissionError('Canonical paths without symlink aliases are required')
    if (settings.get(POLICY) != verify_binding(directory)
            or settings.get(previous.POLICY) != previous.policy_binding()
            or digest(directory / 'spec.json') != settings.get('run_spec_sha256')):
        raise ValueError('Runtime worker version/specification binding changed')
    spec = read(directory / 'spec.json')
    relative = root.relative_to(directory).parts
    if (len(relative) != 5 or relative[0] not in ('attempts', 'diagnostics')
            or relative[2:4] != ('workspace', 'cases') or relative[4] != spec['case_id']
            or job.parent != directory / relative[0] / relative[1]):
        raise PermissionError('Worker root must be the exact current-case attempt or diagnostic workspace')
    diagnostic = relative[0] == 'diagnostics'
    diagnostic_operations = ('diagnose', 'known_diagnostic', 'inspect_b', 'render_views')
    if diagnostic:
        if (settings.get('operation') not in diagnostic_operations or job.name != 'diagnostic_job.json'
                or settings.get('phase') is not None or settings.get('stability_original_worker') != 'stage_worker.py'):
            raise PermissionError('Diagnostic workspace is only valid for a bound diagnostic job')
        if settings.get('operation') == 'inspect_b' and settings.get('stage') not in ('candidates', 'repair', 'assembly'):
            raise PermissionError('B inspection is not a generation-role diagnostic')
        if settings.get('operation') == 'render_views':
            import workflow_policy_v1
            workflow_policy_v1.verify(directory)
            stage = settings.get('stage')
            if (stage not in ('trellis', 'cleanup', 'scale', 'solid', 'candidates', 'repair', 'assembly')
                    or (stage not in ('candidates', 'repair', 'assembly')
                        and 'repair' in (settings.get('parameters') or {}).get('stages', []))):
                raise PermissionError('Read-only views require the current specialist A-mesh scope')
    elif settings.get('operation') in diagnostic_operations or job.name not in ('worker_job.json', 'inspection_job.json', 'region_job.json'):
        raise PermissionError('Attempt job type does not match its workspace')
    if settings.get('stability_original_worker') not in ('stage_worker.py', 'reliability_worker_v1.py'):
        raise ValueError('Unexpected runtime worker delegate')
    stored = read(job)
    if any(stored.get(key) != value for key, value in settings.items() if key != 'job'):
        raise ValueError('Worker payload differs from its bound job file')
    return directory, root


def run(settings):
    directory, root = validate(settings)
    try:
        with stability_mm_colors_v1.scope(), stability_preflight_v1.scope(directory), stability_solid_v1.scope():
            if settings.get('preserved_solid_source'):
                if settings.get('stage') != 'solid' or settings.get('operation') != 'reinspect' or settings.get('phase') != 'inspect':
                    raise PermissionError('Preserved solid validation is inspection-only')
                from stability_preserved_solid_v1 import finish_preserved
                finish_preserved(settings)
            if settings['stability_original_worker'] == 'reliability_worker_v1.py':
                import reliability_worker_v1
                reliability_worker_v1.run(settings)
            else:
                import stage_worker
                stage_worker.main(settings)
            if (settings.get('stage') == 'solid' and settings.get('phase') == 'execute'
                    and settings.get('operation') in ('novel', 'known')):
                stability_solid_v1.compact_authored_solid(root)
    except Exception as error:
        save(root / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job
    settings = read(job)
    settings['job'] = str(job)
    run(settings)


if __name__ == '__main__':
    main()
