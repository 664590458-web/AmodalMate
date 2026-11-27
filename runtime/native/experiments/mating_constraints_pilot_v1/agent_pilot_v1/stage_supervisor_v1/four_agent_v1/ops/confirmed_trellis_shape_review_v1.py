from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]

import confirmed_key_delivery_v1 as original
from trellis_shape_review_v1 import Controller, POLICY, initialize_shape_review


class LiveController(original.foreground.LiveController, Controller):
    pass


def main():
    previous = original.LiveController, original.initialize_delivery, original.POLICY
    try:
        original.LiveController, original.initialize_delivery, original.POLICY = LiveController, initialize_shape_review, POLICY
        return original.main()
    finally:
        original.LiveController, original.initialize_delivery, original.POLICY = previous


if __name__ == '__main__':
    main()
