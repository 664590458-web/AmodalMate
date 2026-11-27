import json
from pathlib import Path

import controller as legacy_controller
from backend import Backend, run_process
from gate import METHOD, POLICY
from memory import Memory
from paths import CPU, digest, object_hash, read, save, verify
from policy import enabled


HERE = Path(__file__).resolve().parent
INSTRUCTIONS = '''
V2 STAGE OWNERSHIP: TRELLIS body/target rubrics concern supported appearance, not proof of a
closed solid. Do not fail an otherwise supported target merely because the raw mesh is open,
has inconsistent winding, or has multiple components. Report those as separate topology issues.
The controller automatically attaches canonical topology tags: open_boundary, inconsistent_winding,
multiple_components, zero_area_face, unresolved_material_structure. Do not invent alternate tags
for these same defects; keep additional tags for genuinely different blocking failures.
Wrong/missing target, global deformation, and hard numerical failure still block progression.
When topology alone blocks raw 3D: retrieve_methods FIRST, then diagnose_raw_mesh. This trusted
probe measures largest component bounds, boundary edges and orientation; listing files or settings
is not a substitute. Known applicable remedies still take priority over invention.
After inspecting the current evidence, authorize_cleanup_trial with an evidence-based cause,
concrete cleanup action, and before/after preservation criterion. It grants repair_only, NOT PASS.
This permits only cleanup -> scale -> solid on copies. Review cleanup preservation, scale
correspondence and solid material structure independently. Never delete large components just
because they are smaller, or infer solidity/duplicate shells from component counts or bounds.
At solid, closed_solid AND material_structure must pass. Until then no candidate freeze, B reading,
local interface repair or assembly. Failed solid trial pauses; no second corridor or blind reroll.
All attempts, diagnostics, wall/API/token and rollback caps still apply and are never reset.
If diagnosis is inconclusive, pausing is valid; report exactly what remains unproved. Do not claim
the generic cleanup policy is a validated repair for this new mesh. Known errors retrieve methods;
new methods stay provisional until independently verified. No GT. Deferred protection is not pass.
'''


class GateMemory(Memory):
    def __init__(self, directory, attachment_type='round_bore_shaft'):
        super().__init__(directory)
        self.attachment_type = attachment_type

    def initialize(self):
        records = super().initialize()
        if not any(row['id'] == METHOD for row in records):
            records.append(dict(id=METHOD, stages=['trellis'], tags=['open_boundary',
                'inconsistent_winding', 'multiple_components', 'zero_area_face', 'unresolved_material_structure'],
                maturity='tested_controller_policy_not_validated_case_repair', operation=None,
                conditions='Supported A/MM body and target appearance, finite raw mesh; trusted geometry probe first.',
                exclusions='No global distortion/missing target/hard failure; no automatic shell deletion; no GT/B.',
                reminder='planar_001 stopped before cleanup. Diagnose components/open edges then consider one bounded cleanup/solid trial; closure alone never proves correct material structure.'))
            save(self.directory/'catalog.json', dict(methods=records), replace=True)
        return records

    def lookup(self, stage, issues):
        records = super().lookup(stage, issues)
        if self.attachment_type != 'planar_seating':
            return records
        excluded = {'shell_selection_v1', 'bore_regularization_v1', 'precision_export_v1',
            'scaled_bore_precision_v1', 'missing_bore_centerline_v1', 'existing_bore_localization_v1',
            'mm_through_hole_prompt_is_not_proof'}
        return [row for row in records if row['id'] not in excluded]


class DiagnosticBackendMixin:
    def diagnose_raw_mesh(self, issue_id):
        issue = next((row for row in self.engine.state['issues'] if row['id'] == issue_id), None)
        if not issue or issue['stage'] != 'trellis':
            raise ValueError('Current raw-mesh failure required')
        attempt = self.engine.latest('trellis')
        if attempt['id'] != issue['attempt'] or attempt['status'] != 'rejected':
            raise ValueError('Diagnosis must reference the current reviewed failure')
        if not any(row['issue_id'] == issue_id for row in self.engine.state['retrievals']):
            raise ValueError('Retrieve methods before diagnosis')
        verify(self.session/attempt['id'], attempt['files'])
        directory, root, event = self.diagnostic_workspace(issue_id, [POLICY, 'component_boundaries'])
        event.update(probe=POLICY, diagnosis_id='raw_mesh_%03d' % len(self.engine.state['events']),
            source_hash=object_hash(attempt['files']))
        self.engine.commit()
        protected = {str(path.relative_to(root)): digest(path) for path in root.rglob('*') if path.is_file()}
        report = directory/'geometry_diagnosis.json'
        try:
            result = run_process([CPU, '-B', str(HERE/'mesh_probe.py'),
                str(root/'outputs/G4/raw.npz'), str(report)], root, directory/'probe.log',
                min(300, self.engine.remaining_seconds()))
            verify(root, protected)
            verify(self.session/attempt['id'], attempt['files'])
            if result != 0:
                event.update(status='failed', returncode=result)
                self.engine.commit()
                return dict(status='diagnostic_failed', stage_acceptance=False)
            evidence = read(report)
            event.update(status='completed', report=str(report.relative_to(self.session)),
                report_sha256=digest(report))
            self.engine.commit()
            return dict(status='diagnostic_completed', diagnosis_id=event['diagnosis_id'],
                evidence=evidence, stage_acceptance=False)
        except Exception:
            event['status'] = 'failed'
            self.engine.commit()
            raise


class GateBackend(DiagnosticBackendMixin, Backend):
    pass


EXTRA_TOOLS = [
    legacy_controller.schema('diagnose_raw_mesh',
        'After retrieval, run a bounded A-only trusted geometry probe of the CURRENT rejected TRELLIS mesh. '
        'Charges the existing diagnostic/time budget; reports components and boundaries, never repairs or certifies solidity.',
        dict(issue_id=legacy_controller.TEXT)),
    legacy_controller.schema('authorize_cleanup_trial',
        'After trusted diagnosis and method retrieval, permit ONE cleanup/scale/solid corridor for topology-only defects. '
        'Requires all appearance rubrics and hard checks passed. NOT final acceptance; B/candidates remain blocked.',
        dict(issue_id=legacy_controller.TEXT, diagnosis_id=legacy_controller.TEXT,
             cause=legacy_controller.TEXT, action=legacy_controller.TEXT, preservation_check=legacy_controller.TEXT)),
]


def install_tools():
    existing = {row['name'] for row in legacy_controller.TOOLS}
    legacy_controller.TOOLS.extend(row for row in EXTRA_TOOLS if row['name'] not in existing)


class GateController(legacy_controller.Controller):
    def snapshot(self):
        messages = super().snapshot()
        instructions = INSTRUCTIONS
        if enabled(self.engine.contract):
            instructions = instructions.replace(
                'Failed solid trial pauses; no second corridor or blind reroll.',
                'A failed solid trial remains unaccepted; keep the same corridor open for a retrieved, evidence-based targeted remedy. '
                'Do not reopen raw generation or skip review. Consecutive no-progress safeguards still apply.')
            instructions = instructions.replace(
                'All attempts, diagnostics, wall/API/token and rollback caps still apply and are never reset.',
                'Cumulative resource usage is preserved and reported as warnings, not hard stops. '
                'Never relax acceptance, skip memory retrieval, or replay unchanged work to escape a failure.')
        messages[0]['content'] += instructions
        text = messages[1]['content'][0]
        snapshot = json.loads(text['text'])
        snapshot['repair_policy'] = self.engine.contract['repair_gate']
        snapshot['repair_passages'] = self.engine.state.get('repair_passages', [])
        if self.engine.contract['attachment_type'] == 'planar_seating':
            snapshot['registered_geometry_adapter'] = dict(type='planar_seating',
                stages=['candidates', 'repair', 'assembly'],
                note='Trusted A-only plane candidates, bounded exterior cap, full-B planar pose search; not bore tools.')
        text['text'] = json.dumps(snapshot, ensure_ascii=False)
        return messages

    def execute(self, name, arguments):
        specification = next((row for row in EXTRA_TOOLS if row['name'] == name), None)
        if specification is None:
            return super().execute(name, arguments)
        if not isinstance(arguments, dict) or set(arguments) != set(specification['parameters']['required']) or any(not isinstance(value, str) for value in arguments.values()):
            raise ValueError('Malformed repair-gate arguments')
        if name == 'diagnose_raw_mesh':
            return self.backend.diagnose_raw_mesh(**arguments)
        return self.engine.authorize_cleanup(**arguments)
