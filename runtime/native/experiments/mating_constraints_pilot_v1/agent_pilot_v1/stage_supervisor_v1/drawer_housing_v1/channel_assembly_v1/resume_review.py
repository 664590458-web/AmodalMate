import fcntl
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
TRIAL = HERE.parent / 'sheet_removal_trial_v1'
sys.path.insert(0, str(TRIAL))
import review_evidence_v4 as previous


class ExportEvidenceController(previous.EvidenceController):
    def snapshot(self):
        messages = super().snapshot()
        evidence = previous.read(TRIAL / 'channel_characterization_v2/report.json')
        root = self.backend.root(self.engine.latest('solid'))
        for label, path in [('native', root / 'outputs/solid_repair_final/raw.npz'),
                            ('GLB', root / 'models/A_solid_repaired_final.glb')]:
            if previous.digest(path) != evidence['source_hashes'][label]:
                raise ValueError('Export evidence no longer describes current solid')
        if previous.digest(evidence['source_agent_diagnostic']) != evidence['source_agent_diagnostic_sha256']:
            raise ValueError('Agent diagnostic changed')
        block = messages[1]['content'][0]
        snapshot = json.loads(block['text'])
        snapshot['independent_current_export_evidence'] = evidence
        snapshot['continuation_scope'] = ('Finish current upstream review on existing geometry. '
            'The user also requests downstream full-B static assembly, performed in a separate continuation. '
            'Current A is a four-wall rectangular through-channel, not a blind pocket. '
            'Core passage is clear, but the larger nominal rectangle intersects local rough walls. '
            'These measurements are independent diagnostic evidence, not automatic acceptance or B fit. '
            'Use existing current-solid diagnostics to reassess; do not repeat generation or completed probes.')
        block['text'] = json.dumps(snapshot, ensure_ascii=False)
        return messages


def main():
    directory = previous.DIRECTORY
    archive = HERE / 'review_resume_authorization'
    with (directory / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = previous.read(directory / 'state.json')
        journal = previous.read(directory / 'agent_run/journal.json')
        if not archive.exists():
            if state['status'] != 'paused_external_review_transport' or journal['pending_response'] is not None:
                raise ValueError('Expected reconciled external-review pause')
            if any(row['status'] == 'started' for row in journal['tools'] + state['events'] if 'status' in row):
                raise ValueError('Uncertain worker execution')
            archive.mkdir()
            for filename in ['state.json', 'agent_run/journal.json', 'agent_run/api_ledger.json', 'agent_run/resource_usage.json']:
                shutil.copyfile(directory / filename, archive / Path(filename).name)
            previous.save(archive / 'release.json', {str(Path(__file__)): previous.digest(__file__)})
            state['events'].append(dict(kind='user_authorized_upstream_review_and_downstream_assembly',
                user_request='继续进行吧，这不还没结束吗；还有装配什么的',
                budget_reset=False, geometry_changed=False, evidence_source=str(TRIAL / 'channel_characterization_v2/report.json')))
            state['status'] = 'active'
            state.pop('stop_reason', None)
            journal.update(status='ready', pending_response=None)
            previous.save(directory / 'state.json', state, replace=True)
            previous.save(directory / 'agent_run/journal.json', journal, replace=True)
        else:
            raise ValueError('Authorization already consumed; inspect state rather than replay')
    previous.EvidenceController = ExportEvidenceController
    sys.argv = [__file__, '--gpu', '3']
    previous.main()


if __name__ == '__main__':
    main()
