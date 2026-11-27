from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'ops'), str(ROOT / 'vendor/controller_http'), str(ROOT.parents[1])]
from stability_runtime_bootstrap_v1 import bootstrap
bootstrap()

from unittest.mock import patch
import mm_review_efficiency_v1 as policy
import stability_runtime_v1 as runtime


class LiveController(policy.Controller):
    def execute(self, role, action, args):
        print(dict(role=role, action=action, stage=self.state.next_stage(), event='starting'), flush=True)
        result = super().execute(role, action, args)
        print(dict(role=role, action=action, status=self.state.data['status'], event='finished'), flush=True)
        return result


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    mode = arguments.pop(0) if arguments and arguments[0] in ('single', 'confirmed', 'batch', 'serial', 'resume') else 'batch'
    if mode == 'resume':
        raise ValueError('Old runs require continue_mm_review_v1 explicit authorization; no silent upgrade')
    if mode == 'single':
        import run_stability_reliability_v1 as original
        with patch.object(original, 'LiveController', LiveController), \
                patch.object(original, 'initialize_stability', policy.initialize_review):
            return original.main(arguments)
    if mode == 'confirmed':
        import confirmed_stability_reliability_v1 as original
        class ConfirmedController(original.original.foreground.LiveController, policy.Controller):
            pass
        with patch.object(sys, 'argv', [__file__, *arguments]), \
                patch.object(original, 'LiveController', ConfirmedController), \
                patch.object(original, 'initialize_stability', policy.initialize_review), \
                patch.object(original, 'POLICY', policy.POLICY):
            return original.main()
    if mode == 'serial':
        import serial_stability_reliability_v1 as original
    else:
        import stability_batch_fixed_v1 as original
    with patch.object(sys, 'argv', [__file__, *arguments]), \
            patch.object(original, 'Controller', policy.ResidentController), \
            patch.object(original, 'initialize_stability', policy.initialize_review), \
            patch.object(original, 'FILES', tuple(sorted(set(original.FILES + runtime.FILES + policy.FILES)))), \
            patch.object(original, '__file__', __file__):
        return original.main()


if __name__ == '__main__':
    main()
