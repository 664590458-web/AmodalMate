from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SUP = HERE.parent
sys.path[:0] = [str(SUP / 'progress_control_v3'), str(SUP)]

from paths import AGENT, CPU, LIBRARY, PROJECT, digest, load, manifest, object_hash, read, save, verify

RUN = HERE / 'run'
PREVIEW = SUP.parents[1] / 'ball_joint_source_audit_20261022_v1/mask_proposal_v2'


def freeze_sources():
    folders = [HERE, SUP, SUP / 'progress_control_v3', AGENT,
        AGENT / 'adaptive_repair_v1', LIBRARY,
        PROJECT / 'methods/bore_regularization_v1', SUP / 'drawer_housing_v1',
        SUP / 'slot_slider_independence_v1']
    return {str(path): digest(path) for folder in folders for path in folder.glob('*.py')}
