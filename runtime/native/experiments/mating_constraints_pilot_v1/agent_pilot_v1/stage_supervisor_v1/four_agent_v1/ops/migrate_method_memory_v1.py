import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import read, save
from method_memory_migration_v1 import MASTER, audit, inspect, migrate


def main(argv=None):
    parser = argparse.ArgumentParser(description='Explicit method-only memory migration; never modifies frozen runs.')
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args(argv)
    report = ROOT / 'reports/method_memory_v1'
    if args.audit:
        result = audit(MASTER)
        save(report / 'audit.json', result)
    elif args.apply:
        preview = read(report / 'migration_preview.json')
        result = migrate(expected_revision=preview['source_revision'])
        save(report / 'migration_result.json', result)
        save(report / 'audit.json', audit(MASTER))
    else:
        records, aliases, result = inspect(ROOT / 'memory')
        save(report / 'migration_preview.json', result)
    print({key: value for key, value in result.items() if key not in ('methods', 'programs') or not isinstance(value, (list, dict))})


if __name__ == '__main__':
    main()
