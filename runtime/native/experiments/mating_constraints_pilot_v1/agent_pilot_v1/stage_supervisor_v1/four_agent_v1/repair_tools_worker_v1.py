import argparse
from pathlib import Path
from unittest.mock import patch

from common import digest, read, save
from repair_tools_v1 import POLICY, policy_binding
import mm_geometry_reasoning as legacy
import mm_local_geometry_v1 as local
import stage_worker


def run(settings):
    directory = Path(settings['run_directory'])
    spec_path = directory / 'spec.json'
    if (settings.get(POLICY) != policy_binding() or settings.get('stage') != 'mm'
            or not Path(settings['root']).resolve().is_relative_to((directory / 'attempts').resolve())
            or digest(spec_path) != settings['run_spec_sha256'] or read(spec_path).get(POLICY) != policy_binding()):
        raise ValueError('Bound MM repair worker, frozen new-run specification and sources required')
    original = legacy.evaluate
    original_file = legacy.proposal_file

    def evaluate(proposal, values):
        if isinstance(proposal, dict) and proposal.get('schema') == local.SCHEMA:
            return local.evaluate(proposal, values)
        if not isinstance(proposal, dict) or proposal.get('schema') != legacy.SCHEMA:
            raise ValueError('GEOMETRY_SCHEMA: use visible_geometry_v1 or local_visible_geometry_v1, not a candidate image')
        return original(proposal, values)

    def proposal_file(path):
        try:
            return original_file(path)
        except (ValueError, OSError) as error:
            raise ValueError('GEOMETRY_PROPOSAL_OUTPUT: write regular /work/proposal.json <=64000 bytes; ' + str(error)) from error

    with patch.object(legacy, 'evaluate', evaluate), patch.object(legacy, 'proposal_file', proposal_file):
        stage_worker.main(settings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    job = parser.parse_args().job
    settings = read(job)
    settings['job'] = str(job)
    try:
        run(settings)
    except Exception as error:
        save(Path(settings['root']) / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise


if __name__ == '__main__':
    main()
