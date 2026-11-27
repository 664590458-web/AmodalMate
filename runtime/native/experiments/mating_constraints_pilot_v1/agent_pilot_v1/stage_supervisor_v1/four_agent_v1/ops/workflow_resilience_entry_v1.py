from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]
from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

from unittest.mock import patch
import mm_review_entry_v1 as original
import workflow_resilience_v1 as policy


class LiveController(policy.Controller):
    pass


def main(argv=None):
    with patch.object(original, 'policy', policy), patch.object(original, 'LiveController', LiveController), \
            patch.object(original, '__file__', __file__):
        return original.main(argv)


if __name__ == '__main__':
    main()
