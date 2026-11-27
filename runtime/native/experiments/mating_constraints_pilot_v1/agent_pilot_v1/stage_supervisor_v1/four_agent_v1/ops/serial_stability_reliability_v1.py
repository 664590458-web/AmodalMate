from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]

import serial_batch_v1 as original
import execution_reliability_v1 as reliability
from body_repair_guidance_v1 import BodyReviewMixin, FILES as BODY_FILES
from repair_tools_v1 import RepairToolsMixin, FILES as REPAIR_FILES
from stability_reliability_v1 import StabilityMixin, FILES, initialize_stability
from serial_resident_v1 import Controller as ResidentController


class Controller(StabilityMixin, RepairToolsMixin, BodyReviewMixin, ResidentController):
    pass


def main():
    files = tuple(sorted(set(original.FILES + BODY_FILES + REPAIR_FILES + FILES)))
    with patch.object(original, 'Controller', Controller), patch.object(original, 'FILES', files), \
            patch.object(original, '__file__', __file__), patch.object(reliability, 'initialize_reliability', initialize_stability):
        return original.main()


if __name__ == '__main__':
    main()
