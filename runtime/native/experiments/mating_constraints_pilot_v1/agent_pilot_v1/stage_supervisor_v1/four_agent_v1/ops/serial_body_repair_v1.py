from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]

import serial_batch_v1 as original
import execution_reliability_v1 as reliability
from body_repair_guidance_v1 import BodyReviewMixin, FILES, initialize_body_review
from serial_resident_v1 import Controller as ResidentController


class Controller(BodyReviewMixin, ResidentController):
    pass


def main():
    with patch.object(original, 'Controller', Controller), patch.object(original, 'FILES', tuple(sorted(set(original.FILES + FILES)))), \
            patch.object(original, '__file__', __file__), patch.object(reliability, 'initialize_reliability', initialize_body_review):
        return original.main()


if __name__ == '__main__':
    main()
