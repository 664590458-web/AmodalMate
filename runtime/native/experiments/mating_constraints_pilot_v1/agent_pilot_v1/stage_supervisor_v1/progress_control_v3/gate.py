import copy
from pathlib import Path

from engine import Supervisor
from paths import digest, object_hash, read, verify
from policy import enabled


POLICY = 'bounded_raw_mesh_repair_v2'
METHOD = 'raw_mesh_diagnosis_then_cleanup_v2'
TOPOLOGY_TAGS = {'open_boundary', 'inconsistent_winding', 'multiple_components',
                 'zero_area_face', 'unresolved_material_structure'}


def contract_v2(original):
    contract = copy.deepcopy(original)
    contract['repair_gate'] = dict(version=POLICY, max_passages=1,
        corridor=['cleanup', 'scale', 'solid'], deadline='solid')
    stage = next(row for row in contract['stages'] if row['id'] == 'trellis')
    stage['rubrics']['target_intent'] = (
        'Visible target appearance and structural relationships agree with accepted MM. '
        'Global distortion, missing target or uncertain target identity fails. '
        'Raw mesh closure/internal solidity is a separate unresolved obligation, '
        'not a reason to reject otherwise supported appearance; never infer solidity from views.')
    return contract


def topology_tags(evidence):
    tags = []
    if evidence.get('watertight') is False:
        tags.append('open_boundary')
    if evidence.get('winding_consistent') is False:
        tags.append('inconsistent_winding')
    if evidence.get('components', 0) > 1:
        tags.append('multiple_components')
    if evidence.get('zero_area_faces', 0) > 0:
        tags.append('zero_area_face')
    if evidence.get('is_volume') is not True:
        tags.append('unresolved_material_structure')
    return tags


class RepairSupervisor(Supervisor):
    def __init__(self, directory, memory):
        super().__init__(directory, memory)
        if self.contract.get('repair_gate', {}).get('version') != POLICY:
            raise ValueError('v2 needs a separately frozen v2 contract; never migrate an old run silently')
        for attempt in self.state['attempts']:
            if attempt['status'] == 'repair_only':
                verify(self.directory / attempt['id'], attempt['files'])

    def open_passages(self):
        return [row for row in self.state.get('repair_passages', [])
                if row['status'] == 'open' and self.state['current']['trellis'] == row['source_attempt']]

    def dependencies(self, stage):
        dependencies = {}
        for parent in self.upstream(stage):
            attempt = self.latest(parent)
            permitted = attempt and attempt['status'] == 'accepted'
            if attempt and attempt['status'] == 'repair_only':
                permitted = (parent == 'trellis' and stage in self.contract['repair_gate']['corridor']
                    and any(row['source_attempt'] == attempt['id'] for row in self.open_passages()))
            if not permitted:
                raise ValueError('Upstream review not accepted or repair debt unresolved: ' + parent)
            verify(self.directory / attempt['id'], attempt['files'])
            dependencies[parent] = attempt['id']
        return dependencies

    def begin(self, stage, operation, parameters, issue_id=None, method_id=None):
        if stage not in self.state['stages']:
            raise ValueError('Invalid stage')
        if self.latest(stage) and self.latest(stage)['status'] == 'repair_only':
            raise ValueError('Repair-only source cannot be regenerated without explicit rollback')
        return super().begin(stage, operation, parameters, issue_id, method_id)

    def authorize_cleanup(self, issue_id, diagnosis_id, cause, action, preservation_check):
        self.ensure_active()
        issue = next((row for row in self.state['issues'] if row['id'] == issue_id), None)
        attempt = self.latest('trellis')
        if not issue or not attempt or issue['attempt'] != attempt['id'] or issue['stage'] != 'trellis' or attempt['status'] != 'rejected':
            raise ValueError('Current reviewed TRELLIS failure required')
        if any(self.latest(stage) for stage in self.contract['repair_gate']['corridor']):
            raise ValueError('Repair passage must precede downstream execution')
        if len(self.state.get('repair_passages', [])) >= self.contract['repair_gate']['max_passages']:
            raise ValueError('Persistent repair-passage budget exhausted')
        self.authorize_resolution('trellis', issue_id, 'default')
        retrieval = next(row for row in reversed(self.state['retrievals']) if row['issue_id'] == issue_id)
        if METHOD not in [row['id'] for row in retrieval['methods']]:
            raise ValueError('Retrieve the registered cleanup applicability lesson first')
        review = next(row for row in reversed(self.state['reviews']) if row['attempt'] == attempt['id'])
        if not all(review['verdicts'].values()) or attempt['receipt'].get('hard_pass') is not True:
            raise ValueError('Global/target appearance or hard-check failure cannot be deferred')
        if not issue['tags'] or not set(issue['tags']) <= TOPOLOGY_TAGS:
            raise ValueError('Only raw topology obligations may enter this corridor')
        event = next((row for row in self.state['events'] if row.get('diagnosis_id') == diagnosis_id), None)
        if not event or event.get('probe') != POLICY or event.get('status') != 'completed' or event['issue_id'] != issue_id:
            raise ValueError('Completed trusted geometry diagnosis required; file/settings listing is insufficient')
        if event['source_hash'] != object_hash(attempt['files']):
            raise ValueError('Stale geometry diagnosis')
        report = (self.directory / event['report']).resolve()
        if not report.is_relative_to(self.directory.resolve()) or digest(report) != event['report_sha256']:
            raise ValueError('Diagnosis changed or outside this run')
        diagnosis = read(report)
        if diagnosis.get('finite_mesh') is not True or not diagnosis.get('components') or not diagnosis.get('component_details'):
            raise ValueError('Geometry diagnosis incomplete')
        if not set(issue['tags']) <= set(topology_tags(diagnosis)):
            raise ValueError('Diagnosis does not support the stated topology defects')
        if not all(isinstance(value, str) and len(value.strip()) >= 12
                   for value in (cause, action, preservation_check)):
            raise ValueError('Explain evidence, targeted cleanup and before/after preservation check')
        verify(self.directory / attempt['id'], attempt['files'])
        passage = dict(source_attempt=attempt['id'], source_hash=object_hash(attempt['files']),
            issue_id=issue_id, diagnosis_id=diagnosis_id, status='open', deadline='solid',
            cause=cause, action=action, preservation_check=preservation_check,
            unresolved=issue['tags'], final_acceptance=False)
        self.state.setdefault('repair_passages', []).append(passage)
        attempt['status'] = 'repair_only'
        self.commit()
        return passage

    def review(self, stage, token, verdicts, issues, reason):
        self.ensure_active()
        if stage not in self.state['stages'] or not self.latest(stage):
            raise ValueError('No current stage artifact to review')
        if not isinstance(issues, list) or any(not isinstance(tag, str) or not tag.strip() for tag in issues):
            raise ValueError('Issue tags must be a list of nonempty strings')
        issues = list(issues)
        if stage == 'trellis':
            issues = sorted(set(issues + topology_tags(self.latest(stage)['receipt'].get('evidence', {}))))
        passages = self.open_passages()
        if stage == 'solid' and passages:
            checks = self.latest(stage)['receipt'].get('checks', {})
            if checks.get('closed_solid') is not True:
                issues.append('unresolved_material_structure')
        result = super().review(stage, token, verdicts, issues, reason)
        if stage == 'solid' and passages:
            if not result['passed'] and enabled(self.contract):
                for passage in passages:
                    passage.setdefault('failed_reviews', []).append(self.latest(stage)['id'])
                    passage['last_failed_attempt'] = self.latest(stage)['id']
                self.commit()
                return result
            for passage in passages:
                passage.update(status='resolved' if result['passed'] else 'failed',
                    resolution_attempt=self.latest(stage)['id'], final_acceptance=result['passed'])
                if result['passed']:
                    source = self.latest('trellis')
                    source.update(status='accepted', accepted_via_repair=self.latest(stage)['id'])
            if not result['passed']:
                self.state.update(status='paused_no_progress',
                    stop_reason='Bounded cleanup/solid trial failed independent final review; no repeat passage or regeneration without a reviewed next plan')
            self.commit()
        return result

    def rollback(self, from_stage, target, reason, tags=None):
        result = super().rollback(from_stage, target, reason, tags)
        for passage in self.state.get('repair_passages', []):
            if passage['status'] == 'open' and self.latest('trellis')['status'] == 'invalidated':
                passage['status'] = 'invalidated'
        self.commit()
        return result
