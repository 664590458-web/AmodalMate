from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SUP = HERE.parent
sys.path[:0] = [str(SUP / 'progress_control_v3'), str(SUP)]
from paths import CPU, PROJECT, digest, load, manifest, object_hash, read, save, verify

RUN = HERE / 'run'
PREVIEW = SUP.parents[1] / 'agent_independence_preview_v1'


def freeze_sources():
    folders = [HERE, SUP, SUP / 'progress_control_v3', SUP / 'drawer_housing_v1',
        SUP / 'drawer_housing_v1/channel_assembly_v1', SUP / 'drawer_housing_v1/sheet_removal_trial_v1',
        SUP.parent / 'adaptive_repair_v1']
    return {str(path): digest(path) for folder in folders for path in folder.glob('*.py')}
