from pathlib import Path
import sys

original_path = list(sys.path)
from completion_uncertainty_v1 import Controller, initialize_uncertainty
sys.path[:] = [str(Path(__file__).resolve().parent), *original_path]
import run_fit_review_v1 as original_entry


def main(argv=None):
    previous = original_entry.Controller, original_entry.initialize_fit_review
    try:
        original_entry.Controller = Controller
        original_entry.initialize_fit_review = initialize_uncertainty
        return original_entry.main(argv)
    finally:
        original_entry.Controller, original_entry.initialize_fit_review = previous


if __name__ == '__main__':
    main()
