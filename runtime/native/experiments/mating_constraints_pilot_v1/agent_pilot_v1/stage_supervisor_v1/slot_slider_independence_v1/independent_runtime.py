import base64
import json
from pathlib import Path
import shutil

from config import HERE, SUP, CPU, digest, manifest, object_hash, read, save, verify
from backend import OUTPUTS, run_process
from runtime import GateBackend, GateController, GateMemory, install_tools
import controller


class IndependentMemory(GateMemory):
    def initialize(self):
        records = super().initialize()
        lessons = [
            ('evidence_before_regeneration', ['mm', 'trellis', 'cleanup', 'solid'],
             'Missing target in one view can be occlusion or an extra sheet. Inspect opposing views and actual material; new diagnostics can reopen the unchanged artifact. Do not regenerate merely to unlock review.'),
            ('conditional_sheet_removal', ['trellis', 'cleanup', 'solid'],
             'A previous housing had an extra disconnected sheet larger than the real housing. Never keep the largest component blindly. A reversible copy-only trial needs explicit component evidence, retention verification and reinspection. Call reuse_sheet_removal to reuse the saved implementation, rather than writing it again.'),
            ('visible_geometry_guidance', ['mm'],
             'A prior prompt-only completion failed; observed straight-edge continuation and symmetry supplied synthetic anchors, not GT. Any new image/geometry guide must use only observed A, preserve outside-mask RGB, and be labelled synthetic rather than observed. Repeated prompt changes without measured progress are not a remedy.'),
            ('rectangular_relation_and_fit', ['candidates', 'repair', 'assembly'],
             'Inspect actual walls before selecting a through-channel versus blind recess relation. A default identity repair is valid if no edit is necessary. Complete B may protrude from an opening; check the engaged slab and all-B collision. Once engagement passes, prefer transverse compatibility rather than unnecessary extra insertion. Preserve symmetric alternatives. No GT or global rescale.'),
        ]
        existing = {record['id'] for record in records}
        for identity, stages, reminder in lessons:
            if identity not in existing:
                records.append(dict(id=identity, stages=stages,
                    tags=['unresolved_quality', 'missing_target', 'unresolved_material_structure', 'uncertain_target_geometry'],
                    operation=None, maturity='conditional_previous_case_lesson_not_universal_repair',
                    conditions='Diagnose applicability from current observations and current artifact.', exclusions='Never copy old case dimensions, pose or geometry.',
                    reminder=reminder))
        save(self.directory / 'catalog.json', dict(methods=records), replace=True)
        return records

    def lookup(self, stage, issues):
        excluded = {'bore_regularization_v1', 'precision_export_v1', 'scaled_bore_precision_v1',
            'missing_bore_centerline_v1', 'existing_bore_localization_v1', 'mm_through_hole_prompt_is_not_proof'}
        return [record for record in super().lookup(stage, issues) if record['id'] not in excluded]


class IndependentBackend(GateBackend):
    def validate_options(self, stage, operation, parameters):
        if stage in ('candidates', 'repair', 'assembly'):
            if not isinstance(parameters, dict) or (operation == 'default' and parameters):
                raise ValueError('Frozen rectangular adapter has no per-case tuning knobs')
            if operation == 'known' and parameters:
                raise ValueError('No parameters supported for downstream learned scripts')
            return
        return super().validate_options(stage, operation, parameters)

    def execute(self, stage, parameters, issue_id=None, method_id=None):
        if stage not in ('candidates', 'repair', 'assembly') or method_id:
            return super().execute(stage, parameters, issue_id, method_id)
        self.validate_options(stage, 'default', parameters)
        attempt = self.engine.begin(stage, 'default', parameters, issue_id)
        root = self.prepare(attempt)
        return self.downstream(attempt, root, False)

    def downstream(self, attempt, root, novel):
        protected = self.protected(root, attempt['stage'])
        directory = self.session / attempt['id']
        save(directory / 'job.json', dict(root=str(root), stage=attempt['stage'], directory=str(directory), novel=novel))
        code = run_process([CPU, '-B', str(HERE / 'downstream_worker.py'), '--job', str(directory / 'job.json')],
            root, directory / 'worker.log', min(1800, self.engine.remaining_seconds()))
        verify(root, protected)
        self.engine.dependencies(attempt['stage'])
        return self.finish(attempt, code == 0)

    def novel(self, stage, issue_id, code, description, conditions, method_id=None):
        if stage not in ('candidates', 'repair', 'assembly'):
            return super().novel(stage, issue_id, code, description, conditions, method_id)
        self.engine.authorize_resolution(stage, issue_id, 'known' if method_id else 'novel', method_id)
        if not isinstance(code, str) or not 1 <= len(code.encode()) <= 24000:
            raise ValueError('Numeric script must be 1..24000 bytes')
        previous = self.engine.latest(stage)
        parameters = {} if method_id else dict(code_sha256=object_hash(code), description=description)
        attempt = self.engine.begin(stage, 'known' if method_id else 'novel', parameters, issue_id, method_id)
        root = self.prepare(attempt, previous)
        (self.session / attempt['id'] / 'program.py').write_text(code)
        result = self.downstream(attempt, root, True)
        if not method_id:
            entry = self.engine.memory.remember(dict(stages=[stage],
                tags=next(row['tags'] for row in self.engine.state['issues'] if row['id'] == issue_id),
                description=description, conditions=conditions), code,
                dict(attempt=attempt['id'], session=str(self.session), result=result))
            attempt['learned_method_id'] = entry['id']
            self.engine.commit()
        return result

    def diagnostic_workspace(self, issue_id, identity):
        directory, root, event = super().diagnostic_workspace(issue_id, identity)
        issue = next(item for item in self.engine.state['issues'] if item['id'] == issue_id)
        if issue['stage'] in ('repair', 'assembly'):
            for path in (self.session / 'input_B').iterdir():
                shutil.copyfile(path, root / 'inputs' / path.name)
            source = self.root(self.engine.latest(issue['stage']))
            for folder in ('stage_repair', 'stage_assembly'):
                if (source / 'outputs' / folder).exists():
                    shutil.copytree(source / 'outputs' / folder, root / 'outputs' / folder)
            event['complete_B_available_after_A_freeze'] = True
            self.engine.commit()
        return directory, root, event

    def finish(self, attempt, process_ok):
        root = self.root(attempt)
        directory = self.session / attempt['id']
        save(directory / 'inspection_job.json', dict(root=str(root), stage=attempt['stage'],
            destination=str(directory / 'inspection'), process_ok=process_ok))
        code = run_process([CPU, '-B', str(HERE / 'inspect_worker.py'), '--job', str(directory / 'inspection_job.json')],
            root, directory / 'inspection.log', min(1200, self.engine.remaining_seconds()))
        if code == 0:
            receipt = read(directory / 'inspection/inspection.json')
        else:
            receipt = dict(hard_pass=False, checks={'independent_checker_completed': False}, media=[], evidence=dict(inspection_returncode=code))
        files = manifest(directory)
        receipt['artifact_hash'] = object_hash(files)
        self.engine.produced(attempt['id'], files, receipt)
        return dict(attempt=attempt['id'], status='awaiting_review', hard_pass=receipt['hard_pass'], next_action='Inspect and review; execution alone is not acceptance')


REASSESS = controller.schema('reassess_existing',
    'Reopen a rejected unchanged artifact for normal review after NEW diagnostics of this exact issue, only if all independent hard checks passed. Not an acceptance override.',
    dict(stage={'type': 'string'}, issue_id={'type': 'string'}, reason={'type': 'string'}))
SHEET = controller.schema('reuse_sheet_removal',
    'Reuse the saved copy-only thin-component removal implementation on the current rejected TRELLIS mesh. Requires method retrieval and explicit evidence for the named component; never keep-largest blindly. Preserves retained triangles exactly and requires normal review.',
    dict(issue_id={'type': 'string'}, component_label={'type': 'integer'}, cause={'type': 'string'}, expected_check={'type': 'string'}))


class IndependentController(GateController):
    def snapshot(self):
        messages = super().snapshot()
        block = messages[1]['content'][0]
        snapshot = json.loads(block['text'])
        snapshot['independence_contract'] = read(self.engine.directory / 'independence.json')
        snapshot['registered_rectangular_adapter'] = dict(
            candidates='A-only wall-normal frame and free-space seeds; independently checked four/five supported wall directions. At most four candidates.',
            repair='Default copies existing geometry without change. Novel mesh restricted to frozen local support regions and <=5% symmetric-difference material volume. B and A global scale immutable.',
            assembly='Complete B fixed; 24 proper frame orientations with axial/lateral seeds, full-B solid collision, nontrivial engaged slab and export recheck. Minimum engagement is 50% of shorter cavity/B axial span. Prefer transverse fit after feasibility.',
            diagnostic='Python code sees /input/inputs and /input/outputs; writes /work/diagnosis.json; no source CAD, network or credentials.',
            novel_proposal_formats={
                'candidates': '/work/candidates.json: list of {frame: proper 3x3 columns in native A axes, seed_local_mm: 3-vector in that frame}. Validator derives actual wall bounds; never provide claimed pass flags.',
                'repair': '/work/repaired.npz: vertices/faces in original native A units; inputs/B_full.ply is mm. Validator recomputes edit region and volume.',
                'assembly': '/work/poses.json: list of {candidate_id, A_to_B_R, A_to_B_t_mm}; rotation maps A CANDIDATE-local mm coordinates to fixed B mm. Full checks are recomputed.',
                'upstream': 'Existing sandbox format: mm A_completed.png; trellis/cleanup/solid repaired.npz; inspect before review.'})
        block['text'] = json.dumps(snapshot, ensure_ascii=False)
        if not self.engine.state['attempts']:
            image = self.engine.directory / 'input_A/A_occluded.png'
            messages[1]['content'].append(dict(type='input_image', detail='high',
                image_url='data:image/png;base64,' + base64.b64encode(image.read_bytes()).decode()))
        messages[0]['content'] += ('\nINDEPENDENT RUN: You own all eight stages through actual static assembly. No human repair or pose-selection fallback. '
            'Complete A/CAD/GT are unavailable. Target is the observed rectangular recess of A, not a round bore, not necessarily a through-channel. '
            'Do not copy dimensions from old examples. B is withheld until A candidates freeze. Reuse conditional lessons before proposing new numeric scripts. '
            'Different view directions and current-material diagnosis can resolve uncertainty without geometry changes. Use reassess_existing when justified. '
            'Do not reject raw TRELLIS topology alone before diagnosing standard cleanup. Do reject genuine missing/wrong target. '
            'All default/known rework plans execute immediately as a transaction, then require review; do not repeat the same plan. '
            'Novel downstream code proposes only candidates/mesh/poses and cannot certify its own output. '
            'If an unsupported action or unresolved failure prevents useful progress, use pause_task with concrete evidence; do not claim success or ask the main session to quietly take over. '
            'Resource totals are soft warnings. A software failure is not proof the geometry is irreparable.')
        return messages

    def execute(self, name, arguments):
        if name == 'reuse_sheet_removal':
            if set(arguments) != {'issue_id', 'component_label', 'cause', 'expected_check'} or type(arguments['component_label']) is not int:
                raise ValueError('Explicit component label, cause and failed check required')
            previous = self.engine.latest('trellis')
            issue = next(row for row in self.engine.state['issues'] if row['id'] == arguments['issue_id'])
            if issue['attempt'] != previous['id'] or previous['status'] != 'rejected':
                raise ValueError('Current rejected TRELLIS source required')
            self.engine.plan_rework(issue['id'], 'novel', None, {}, arguments['cause'],
                ['current_failure.evidence', 'current_failure.media'],
                'Reuse prior exact-retention thin-component trial on a copy; inspect before adoption.', arguments['expected_check'])
            attempt = self.engine.begin('trellis', 'novel', dict(reused_method='conditional_sheet_removal',
                component_label=arguments['component_label']), issue['id'])
            root = self.backend.prepare(attempt, previous)
            protected = self.backend.protected(root, 'trellis')
            directory = self.engine.directory / attempt['id']
            save(directory / 'job.json', dict(root=str(root), component_label=arguments['component_label']))
            code = run_process([CPU, '-B', str(HERE / 'sheet_worker.py'), '--job', str(directory / 'job.json')],
                root, directory / 'worker.log', min(600, self.engine.remaining_seconds()))
            verify(root, protected)
            self.engine.dependencies('trellis')
            return self.backend.finish(attempt, code == 0)
        if name == 'reassess_existing':
            if set(arguments) != {'stage', 'issue_id', 'reason'}:
                raise ValueError('Malformed reassessment')
            attempt = self.engine.latest(arguments['stage'])
            issue = next(row for row in self.engine.state['issues'] if row['id'] == arguments['issue_id'])
            consumed = {signature for row in self.engine.state['events'] if row.get('kind') == 'evidence_reassessment'
                for signature in row['diagnostic_signatures']}
            fresh = [row['signature'] for row in self.engine.state['events'] if row.get('kind') == 'diagnostic'
                and row.get('issue_id') == issue['id'] and row.get('status') == 'completed' and row['signature'] not in consumed]
            if attempt['status'] != 'rejected' or issue['attempt'] != attempt['id'] or not attempt['receipt']['hard_pass'] or not fresh:
                raise ValueError('Need new exact-issue diagnostics and passing hard checks for current rejected artifact')
            self.engine.dependencies(arguments['stage'])
            verify(self.engine.directory / attempt['id'], attempt['files'])
            self.engine.state['events'].append(dict(kind='evidence_reassessment', status='completed',
                diagnostic_signatures=fresh, attempt=attempt['id'], reason=arguments['reason'], geometry_changed=False))
            attempt['status'] = 'awaiting_review'
            self.engine.commit()
            return dict(status='awaiting_review', accepted=False, geometry_changed=False)
        result = super().execute(name, arguments)
        if name == 'plan_rework' and arguments['operation'] in ('default', 'known'):
            issue = next(row for row in self.engine.state['issues'] if row['id'] == arguments['issue_id'])
            execution = self.backend.execute(issue['stage'], json.loads(arguments['parameters_json']),
                arguments['issue_id'], arguments['method_id'] or None)
            return dict(validated_plan=result, execution=execution, next_action='review_stage')
        return result


def register_tools():
    install_tools()
    for tool in (REASSESS, SHEET):
        if tool['name'] not in {entry['name'] for entry in controller.TOOLS}:
            controller.TOOLS.append(tool)
