import sys
from pathlib import Path

original_path = list(sys.path)
from trellis_shape_review_v1 import Controller, initialize_shape_review
sys.path[:] = [str(Path(__file__).resolve().parent), *original_path]
import run_key_delivery_v1 as original


class LiveController(Controller):
    def execute(self, role, action, args):
        print(dict(role=role, action=action, stage=self.state.next_stage()), flush=True)
        result = super().execute(role, action, args)
        print(dict(status=self.state.data['status'], next_stage=self.state.next_stage()), flush=True)
        return result


def main(argv=None):
    previous = original.LiveController, original.initialize_delivery
    try:
        original.LiveController, original.initialize_delivery = LiveController, initialize_shape_review
        return original.main(argv)
    finally:
        original.LiveController, original.initialize_delivery = previous


if __name__ == '__main__':
    main()
