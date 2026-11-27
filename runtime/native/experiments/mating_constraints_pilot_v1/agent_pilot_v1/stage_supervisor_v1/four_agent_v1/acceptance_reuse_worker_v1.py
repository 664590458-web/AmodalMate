import argparse
from pathlib import Path

from common import read, save
import assembly_compute_worker_v1 as original
from acceptance_reuse_compute_v1 import scope


def run(settings):
    previous = original.assembly_scope
    try:
        original.assembly_scope = scope
        return original.run(settings)
    finally:
        original.assembly_scope = previous


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', type=Path, required=True)
    settings = read(parser.parse_args().job)
    try:
        run(settings)
    except Exception as error:
        save(Path(settings['root']) / 'failure.json', dict(error_type=type(error).__name__, reason=str(error)[:2400]))
        raise
