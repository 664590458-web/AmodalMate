from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]

import confirmed_schema_v1 as confirmed
import foreground_fit_v1 as foreground
from common import read, save
from key_delivery_v1 import Controller, POLICY, initialize_delivery


class LiveController(foreground.LiveController, Controller):
    pass


def main():
    previous = confirmed.initialize_schema, confirmed.LiveController, confirmed.prepare
    previous_foreground = foreground.LiveController
    previous_initializer = confirmed.confirmed.confirmed.initialize_fit_review

    def prepare(args):
        previous[2](args)
        report = ROOT / 'reports' / args.run_name
        plan = read(report / 'plan.json')
        plan.update(current_policy=POLICY, workflow_version='v1', key_delivery=True,
            compact_memory_details=True, full_debug_default=False)
        save(report / 'plan.json', plan)

    try:
        confirmed.initialize_schema = initialize_delivery
        confirmed.LiveController = LiveController
        confirmed.prepare = prepare
        return confirmed.main()
    finally:
        confirmed.initialize_schema, confirmed.LiveController, confirmed.prepare = previous
        foreground.LiveController = previous_foreground
        confirmed.confirmed.confirmed.initialize_fit_review = previous_initializer


if __name__ == '__main__':
    main()
