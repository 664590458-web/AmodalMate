import argparse
from pathlib import Path

from checks import inspect_stage
from paths import read


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--job',type=Path,required=True)
    job=read(parser.parse_args().job)
    inspect_stage(Path(job['root']),job['stage'],Path(job['destination']),job['process_ok'])
