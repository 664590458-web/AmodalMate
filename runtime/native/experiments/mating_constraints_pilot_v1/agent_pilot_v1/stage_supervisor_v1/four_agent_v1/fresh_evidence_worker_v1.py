from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import fresh_evidence_runtime_v1 as runtime
import preflight_evidence_repair_v1 as evidence
import stability_preflight_v1 as preflight
import unattended_worker_v1 as original


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run', type=Path, required=True)
    args, unused = parser.parse_known_args(arguments)
    runtime.verify(args.run)
    with runtime.clock.scope(), patch.object(original, 'measurement_scope', runtime.measurement_scope), \
            patch.object(preflight, 'BASE_PREFLIGHT', evidence.preflight):
        original.main(arguments)


if __name__ == '__main__':
    main()
