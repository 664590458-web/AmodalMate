from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]

from common import read
import stability_batch_ten_v1 as original
from stability_results_v1 import render
from serial_stability_reliability_v1 import Controller
from stability_reliability_v1 import FILES, initialize_stability


def main():
    files = tuple(sorted(set(original.FILES + FILES)))
    original_health = original.services_healthy

    def services_healthy(services, endpoints):
        arguments = sys.argv[1:]
        if '--batch' in arguments:
            directory = Path(arguments[arguments.index('--batch') + 1]).resolve()
            pause = directory / 'queue_pause.json'
            while pause.exists() and read(pause).get('paused'):
                if not original_health(services, endpoints):
                    return False
                render(directory)
                time.sleep(30)
        return original_health(services, endpoints)

    with patch.object(original, 'Controller', Controller), \
            patch.object(original, 'initialize_repair_tools', initialize_stability), \
            patch.object(original, 'FILES', files), patch.object(original, '__file__', __file__), \
            patch.object(original, 'write_gallery', render), patch.object(original, 'services_healthy', services_healthy):
        return original.main()


if __name__ == '__main__':
    main()
