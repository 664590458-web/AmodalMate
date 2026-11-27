import argparse
from pathlib import Path

from common import read
import precision_region_worker_v1 as worker
from precision_roundtrip_check_v1 import precision_check
from precision_roundtrip_recovery_v1 import verified_overlay


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', required=True)
    worker.precision_check = precision_check
    worker.verified_overlay = verified_overlay
    worker.inspect(read(parser.parse_args().job))
