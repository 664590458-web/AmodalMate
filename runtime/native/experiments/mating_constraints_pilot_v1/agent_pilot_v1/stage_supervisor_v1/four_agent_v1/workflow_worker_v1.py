from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import workflow_policy_v1 as policy
import workflow_acceptance_v1 as acceptance
import workflow_metrics_v1 as metrics
import active_time_v1 as clock
import unattended_worker_v1 as original
import acceptance_timeout_recovery_v1 as timeout
import stability_preflight_v1 as preflight


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run', type=Path, required=True)
    args, unused = parser.parse_known_args(arguments)
    policy.verify(args.run)
    with clock.scope(), metrics.session(args.run), patch.object(original, 'measurement_scope', acceptance.measurement_scope), \
            patch.object(timeout, 'Runner', acceptance.Runner), patch.object(preflight, 'BASE_PREFLIGHT', acceptance.preflight):
        original.main(arguments)


if __name__ == '__main__':
    main()
