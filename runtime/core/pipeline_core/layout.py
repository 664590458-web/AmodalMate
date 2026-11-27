"""The checkout is explicit when the controller runs from a staged release."""
import os
from pathlib import Path

CHECKOUT = Path(os.environ.get('AMODAL_MATE_ROOT', Path(__file__).resolve().parents[3])).resolve()
NATIVE = CHECKOUT / 'runtime/native/experiments/mating_constraints_pilot_v1/agent_pilot_v1/stage_supervisor_v1/four_agent_v1'
