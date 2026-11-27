import argparse
import fcntl
from pathlib import Path
import re

from assembly_fit_review_v1 import Controller, POLICY, initialize_fit_review
from common import HERE, read
from run import CASES, initialize, initialize_approved
from stage_workflow_v1 import State as WorkflowState
from state import State as HistoricalState


def main(argv=None):
    parser = argparse.ArgumentParser(description='Four-role v1: B-guided adaptation and qualitative structure review, without material-budget gates.')
    parser.add_argument('operation', choices=['init', 'init-new', 'status', 'run'])
    parser.add_argument('--case', choices=[*CASES, 'new', 'corner'], default='ball')
    parser.add_argument('--preview', type=Path)
    parser.add_argument('--gpu')
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--revision', default='v1')
    parser.add_argument('--run-name')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'v[1-9][0-9]*', args.revision):
        parser.error('Invalid revision')
    if args.run_name and not re.fullmatch(r'[a-z][a-z0-9_]{0,63}_v[1-9][0-9]*', args.run_name):
        parser.error('Invalid isolated run name')
    if args.operation == 'init-new':
        if args.preview is None:
            parser.error('--preview is required')
        name = args.run_name or ('corner_case_' + args.revision if args.case == 'corner' else 'new_case_v1')
        initialize_fit_review(initialize_approved, args.preview, args.gpu, name)
        return
    if args.operation == 'init':
        if args.case not in CASES or args.run_name:
            parser.error('Use init with --case ball/channel; new previews use init-new')
        initialize_fit_review(initialize, args.case, args.revision)
        return
    name = (('new_case_' if args.case == 'new' else 'corner_case_') + args.revision
        if args.case in ('new', 'corner') else args.case + '_regression_' + args.revision)
    directory = HERE / 'runs' / (args.run_name or name)
    if args.operation == 'status' or not args.send:
        state_type = WorkflowState if POLICY in read(directory / 'spec.json') else HistoricalState
        state = state_type(directory)
        print(dict(status=state.data['status'], role=state.role(), stage=state.next_stage(), pending=state.data['pending']))
        return
    with (directory / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(Controller(directory).live())


if __name__ == '__main__':
    main()
