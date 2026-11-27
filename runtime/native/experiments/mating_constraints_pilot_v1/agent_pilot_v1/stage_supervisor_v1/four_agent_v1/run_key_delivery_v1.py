import argparse
from pathlib import Path
import sys

original_path = list(sys.path)
from key_delivery_v1 import Controller, initialize_delivery
sys.path[:] = [str(Path(__file__).resolve().parent), *original_path]
import run_fit_review_v1 as original_entry


class LiveController(Controller):
    def execute(self, role, action, args):
        print(dict(role=role, action=action, stage=self.state.next_stage()), flush=True)
        result = super().execute(role, action, args)
        print(dict(status=self.state.data['status'], next_stage=self.state.next_stage()), flush=True)
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--keep-debug', action='store_true')
    options, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    previous = original_entry.Controller, original_entry.initialize_fit_review
    try:
        original_entry.Controller = LiveController
        original_entry.initialize_fit_review = lambda initializer, *args, **kwargs: initialize_delivery(
            initializer, *args, keep_debug=options.keep_debug, **kwargs)
        return original_entry.main(remaining)
    finally:
        original_entry.Controller, original_entry.initialize_fit_review = previous


if __name__ == '__main__':
    main()
