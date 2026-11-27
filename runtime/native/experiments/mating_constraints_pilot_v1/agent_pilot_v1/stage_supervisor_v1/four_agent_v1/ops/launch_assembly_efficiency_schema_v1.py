import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resume_environment import CPU, ROOT, prepare_dependencies


def main(argv=None):
    arguments = sys.argv[1:] if argv is None else argv
    environment, validation = prepare_dependencies()
    os.execve(CPU, [CPU, '-B', str(ROOT / 'run_assembly_efficiency_schema_v1.py'), *arguments], environment)


if __name__ == '__main__':
    main()
