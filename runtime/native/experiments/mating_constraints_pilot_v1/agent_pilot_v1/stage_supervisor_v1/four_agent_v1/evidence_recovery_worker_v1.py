from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import evidence_recovery_v1 as recovery
import preflight_evidence_repair_v1 as evidence
import stability_preflight_v1 as preflight
import unattended_worker_v1 as original


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run', type=Path, required=True)
    args, unused = parser.parse_known_args()
    recovery.verify(args.run)
    with ExitStack() as stack:
        stack.enter_context(recovery.budget_scope(args.run))
        stack.enter_context(patch.object(preflight, 'BASE_PREFLIGHT', evidence.preflight))
        original.main(sys.argv[1:])


if __name__ == '__main__':
    main()
