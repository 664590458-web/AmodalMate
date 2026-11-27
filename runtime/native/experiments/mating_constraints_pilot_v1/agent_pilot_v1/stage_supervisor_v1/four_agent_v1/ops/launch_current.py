import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resume_environment import CPU, ROOT, prepare_dependencies


if __name__ == '__main__':
    environment, validation = prepare_dependencies()
    os.execve(CPU, [CPU, '-B', str(ROOT / 'run_current.py'), *sys.argv[1:]], environment)
