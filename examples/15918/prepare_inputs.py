"""Regenerate the verified 15918 inputs from a local j1.0.0/joint directory."""
import runpy
from pathlib import Path
import sys

if __name__ == '__main__':
    tools = Path(__file__).resolve().parents[2] / 'tools'
    sys.path.insert(0, str(tools))
    runpy.run_path(str(tools / 'prepare_case.py'), run_name='__main__')
