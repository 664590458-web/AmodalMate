import argparse
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT / 'experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1'
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description='Default four-role v1 entry; repaired new runs, frozen historical runs',
        add_help=False)
    parser.add_argument('mode', nargs='?')
    parser.add_argument('--batch', type=Path)
    options, unused = parser.parse_known_args(arguments)
    if options.batch and (options.batch / 'plan.json').is_file():
        plan = json.loads((options.batch / 'plan.json').read_text())
        if 'workflow_convergence_v1' not in plan:
            if options.mode != 'status':
                parser.error('Historical batch is frozen. Use its recorded legacy/recovery entry explicitly; no automatic upgrade.')
            from unattended_v1 import main as historical
            return historical(arguments)
    from workflow_v1 import main as current
    return current(arguments)


if __name__ == '__main__':
    main()
