import base64
import json
import sys

from config import HERE, SUP, digest, load, read, save, verify
from diagnostic_tools import validate_reference, zero_area_count
from edit_policy import policy_record

gate_runtime = load('ball_gate_runtime', SUP / 'progress_control_v3/runtime.py')
sys.modules['runtime'] = gate_runtime
GateBackend = gate_runtime.GateBackend
GateController = gate_runtime.GateController
GateMemory = gate_runtime.GateMemory
install_tools = gate_runtime.install_tools
shared = load('ball_shared_runtime', SUP / 'slot_slider_independence_v1/independent_runtime.py')


class SphereMemory(shared.IndependentMemory):
    def initialize(self):
        records = super().initialize()
        identity = 'bounded_envelope_edit_is_not_minimal_repair'
        if not any(item['id'] == identity for item in records):
            records.append(dict(id=identity, stages=['repair', 'assembly'],
                tags=['excessive_material_change', 'material_change_exceeded', 'bottom_breach', 'edit_fidelity'],
                maturity='known_failure_lesson', operation=None,
                conditions='A bounded convex-envelope cavity repair can overfill exterior concavities or breach thin backing.',
                exclusions='No case dimensions, old candidate or GT transferred. This is not a validated alternative repair.',
                reminder='Do not equate symmetric-difference material change with pure sphere subtraction or a lower bound for all repairs. '
                    'Measure added and removed material separately; check backing and actual fit. '
                    'Reuse applicable old tools, then investigate a genuinely bounded alternative in a diagnostic sandbox if needed. '
                    'A failed default does not prove all repairs impossible; speculative final acceptance is forbidden, diagnostic trials are allowed.'))
            save(self.directory / 'catalog.json', dict(methods=records), replace=True)
        return records

    def lookup(self, stage, issues):
        return [item for item in super().lookup(stage, issues)
            if item['id'] != 'rectangular_relation_and_fit']


class SphereBackend(shared.IndependentBackend):
    def validate_options(self, stage, operation, parameters):
        if stage in ('repair', 'candidates', 'assembly') and operation == 'known' and isinstance(parameters, dict):
            validate_reference(parameters)
            return
        if stage == 'mm' and self.engine.latest('mm') is None and operation == 'default':
            if parameters.get('seed', 42) != 42 or parameters.get('steps', 28) != 28:
                raise ValueError('Initial MM uses seed 42 and 28 steps')
            if parameters.get('prompt', self.engine.contract['intent']) != self.engine.contract['intent']:
                raise ValueError('Use the frozen short prompt for initial MM')
        return super().validate_options(stage, operation, parameters)

    def preflight(self, stage, issue_id, method_id, parameters):
        self.engine.authorize_resolution(stage, issue_id, 'known', method_id)
        entry = self.engine.memory.require(method_id)
        if stage == 'repair' and entry['operation'] == 'collinear':
            if parameters:
                raise ValueError('Collinear method takes no reference parameters')
            previous = self.engine.latest(stage)
            verify(self.engine.directory / previous['id'], previous['files'])
            source = self.root(previous) / 'outputs/stage_repair/repaired.npz'
            count = zero_area_count(source)
            if count == 0:
                receipt = dict(verified_by_executor=True, reason='Current repair mesh has zero exactly zero-area faces',
                    source_sha256=digest(source), zero_area_faces=count, diagnostic_only=True)
                self.engine.method_outcome(issue_id, method_id, 'not_applicable', receipt)
                return dict(status='not_applicable', receipt=receipt)
        return super().preflight(stage, issue_id, method_id, parameters)


class SphereController(shared.IndependentController):
    def snapshot(self):
        messages = GateController.snapshot(self)
        snapshot = json.loads(messages[1]['content'][0]['text'])
        snapshot['independence_contract'] = read(self.engine.directory / 'independence.json')
        snapshot['current_edit_region_policy'] = policy_record()
        snapshot['authorized_continuation'] = self.engine.contract.get('continuation')
        journal_path = self.engine.directory / 'agent_run/journal.json'
        if journal_path.exists():
            snapshot['recent_tool_outcomes'] = [dict(name=row['name'], status=row['status'],
                arguments=row['arguments'], result_excerpt=json.dumps(row.get('result'), ensure_ascii=False)[:1800])
                for row in read(journal_path)['tools'][-6:]]
        snapshot['registered_spherical_adapter'] = dict(
            candidates='A-only concave sphere proposals checked against inward normals, free center, open mouth and distributed backing material. At most four frozen centers/opening axes; old edit boxes are diagnostic references, not admissibility boundaries.',
            repair='B-only convex sphere fitting after A freeze. B is immutable. Fixed edit-region and 5% material-change protection are disabled by user: measure edits but do not reject a proposal just for exceeding these historical thresholds. Nominal zero clearance, 0.001mm numeric radial tolerance and no global rescale remain.',
            assembly='Fixed complete B, search rigid A poses with sphere centers coincident, multiple tilt/roll angles; require radial fit, distributed support, open cavity, all-B collision <=1e-6 mm^3 and GLB reload checks. Preserve multiple equivalent solutions.',
            candidates_format='/work/candidates.json: list of {center_mm:[x,y,z], radius_mm:number, opening_axis:[x,y,z]} in scaled A native axes. Validator recomputes evidence; no claimed flags.',
            repair_format='/work/repaired.npz: vertices/faces in original native A units. Independent valid-solid, structural review and full-fit checks apply. Total, added and removed material and fixed-region overlap are diagnostic only.',
            assembly_format='/work/poses.json: list of {candidate_id:string,A_to_B_R:proper3x3,A_to_B_t_mm:[x,y,z]}. No scale or B edits.',
            diagnostics='A-only until candidate freeze. Complete B available in downstream diagnostics and proposal sandboxes only. No GT/source CAD/network/credentials.',
            known_ray_parameters={'reference': {'rays': [{'origin_mm': ['x', 'y', 'z'], 'axis': ['dx', 'dy', 'dz']}]}},
            known_collinear_parameters={}, diagnosis_output='Write /work/diagnosis.json as regular JSON of at most 16000 bytes.')
        messages[1]['content'][0]['text'] = json.dumps(snapshot, ensure_ascii=False)
        messages[0]['content'] += (
            '\nRun ALL eight stages through final static assembly and export validation, not just MM. '
            'The target is a rounded spherical socket with a bottom, NOT a through-hole. '
            'Use the visible left concavity and rim to restore the masked right side; no filled cap or new central bore. '
            'MM/TRELLIS visual acceptance is not exact spherical geometry or final assembly success. '
            'Do not reject raw 3D solely for topology before the registered cleanup diagnosis/corridor. '
            'Known applicable fixes first; do not redo old failures. Novel proposals remain independently checked. '
            'Default/known rework plans execute immediately and require review; do not duplicate the plan. '
            'Use reassess_existing only after new diagnostics justify unchanged-artifact review. '
            'Never use old bore/rectangular constraints for this spherical pair. '
            'No main-session rescue. No identical rerolls or seed-only retries. '
            'The original predictions came from a fresh full run; any later policy revision must be explicitly recorded, never relabelled as the original protocol. '
            'Known diagnostics accept the documented reference.rays schema; do not invent parameter keys. '
            'The default repair uses a convex envelope within the frozen region and is not guaranteed minimal. '
            'The user has now disabled fixed edit-region rejection. The default box is only a tool scope, not a boundary for novel proposals. '
            'Do not pause, regenerate, or demand local rework solely because a modification exceeds that box or a 2D-derived protection boundary. '
            'Still inspect unsupported global distortion, lost backing, closed mouth or other actual structural damage. '
            'Record region protection as disabled, never passed; visible protection remains deferred. '
            'The user also disabled the 5% total material-change gate. Measure edits, but never stop solely for exceeding 5%. Material protection is disabled, not passed. '
            'Historical failed receipts retain old policy conclusions; apply the current policy to NEW proposals, never relabel old attempts. '
            'Changing policy does not repair geometry. Use the preserved failed assembly evidence and diagnostics, retrieve applicable methods and make a targeted repair via rollback if required. '
            'Do not rerun the identical 60-pose search on unchanged geometry, or repeat prior diagnostics without a new hypothesis. '
            'Agent-defined editable-region planning is future work, not an implemented capability. '
            'Added plus removed material is symmetric difference, not a necessary removal lower bound. '
            'After an evidenced failure, use diagnostics and bounded exploratory trials to develop a new remedy when known methods do not apply. '
            'A diagnostic trial need not already be a proven successful repair; do not require its conclusion before allowing investigation. '
            'Do not stop merely because the default failed, but stop for concrete infeasibility, unavailable capabilities or demonstrable lack of progress. '
            'If truly blocked, preserve the failure and concrete missing evidence rather than claim success.'
        )
        if not self.engine.state['attempts']:
            image = self.engine.directory / 'input_A/A_occluded.png'
            messages[1]['content'].append(dict(type='input_image',
                image_url='data:image/png;base64,' + base64.b64encode(image.read_bytes()).decode(), detail='high'))
        return messages


def register_tools():
    shared.register_tools()
