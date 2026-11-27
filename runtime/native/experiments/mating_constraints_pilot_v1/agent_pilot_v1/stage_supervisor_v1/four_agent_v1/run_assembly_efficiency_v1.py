from pathlib import Path
import sys

original_path = list(sys.path)
from assembly_efficiency_v1 import Controller, initialize_efficient_assembly
sys.path[:] = [str(Path(__file__).resolve().parent), *original_path]
import run_fit_review_v1 as original_entry


def main(argv=None):
    previous = original_entry.Controller, original_entry.initialize_fit_review
    try:
        original_entry.Controller = Controller
        original_entry.initialize_fit_review = initialize_efficient_assembly
        return original_entry.main(argv)
    finally:
        original_entry.Controller, original_entry.initialize_fit_review = previous


if __name__ == '__main__':
    main()
