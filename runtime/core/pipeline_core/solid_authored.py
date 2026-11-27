import copy
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import workflow_contracts_v1 as contracts

from . import solid_preparation as preparation
from .storage import digest, object_hash, read, save


POLICY = 'source_bound_solid_authoring_v1'
REPAIR_INPUT = 'inputs/solid_repair_source.npz'
INSTRUCTIONS = '''For solid operation=novel, supply code and an evidence-grounded plan citing the
current accepted cleanup and the selected source. Choose parameters.solid_source=current_solid to
repair the current reviewed solid, or cleanup to rebuild from accepted cleanup. Empty parameters
retain the legacy cleanup choice. For current_solid read /input/inputs/solid_repair_source.npz;
for cleanup read /input/outputs/official_geometry_standard/G4/raw.npz. Write /work/repaired.npz
in native coordinates. Current-solid code executes even when the input is already Boolean-usable:
technical validity does not mean the visible defect is repaired. Only the cleanup route preserves
an already Boolean-usable cleanup unchanged. No automatic voxel fallback. Preserve supported openings,
contours and side features. Global recovery authorization, method retrieval and existing limits
still apply. A new candidate requires independent solid/Boolean/export checks and the same bound
before/after visual review; execution success does not mean visual acceptance. For current-solid
repair review both cleanup-to-result and repair-input-to-result image pairs using the existing
solid_comparison checks. Neither route is compulsory; agent chooses based on concrete evidence.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)),
        evidence_sha256=digest(Path(__file__).with_name('solid_repair_evidence.py')))


def enabled(spec):
    if POLICY not in spec:
        return False
    if spec[POLICY] != binding() or not preparation.enabled(spec):
        raise ValueError('Authored solid repair requires its exact binding and preserved solid policy')
    return True


def action_schema(state, role, action, result):
    if not enabled(state.spec) or role != 'trellis' or action != 'execute_stage' or not preparation.active(state):
        return result
    result = copy.deepcopy(result)
    result['properties']['operation'] = contracts.field('string', enum=['default', 'novel', 'reinspect'])
    result['properties']['code'] = contracts.field(['string', 'null'], description=INSTRUCTIONS)
    result['properties']['parameters']['properties']['solid_source'] = contracts.field('string',
        enum=['cleanup', 'current_solid'], description='Explicit novel repair source; default/reinspect do not accept this field.')
    return result


def parameter_contract(state, stage, result):
    if stage != 'solid' or not enabled(state.spec):
        return result
    result = copy.deepcopy(result)
    result.update(allowed_keys=['solid_preparation', 'solid_source'],
        operation_parameters=dict(
            default=dict(required=['solid_preparation'], allowed=['solid_preparation']),
            novel=dict(required=[], allowed=['solid_source'],
                solid_source=['cleanup', 'current_solid'], default_source='cleanup', code_required=True),
            reinspect=dict(required=[], allowed=[])),
        authored_repair=INSTRUCTIONS,
        parameter_dispatch='The bound wrapper consumes source/preparation fields before native execution. '
            'Fields are operation-specific; do not combine solid_preparation with novel.')
    return result


def request(state, role, stage, operation, parameters, code, method, plan=None):
    if stage != 'solid' or operation != 'novel' or not enabled(state.spec):
        return preparation.request(state, role, stage, operation, parameters, code, method)
    if role != 'trellis' or method or set(parameters or {}) - {'solid_source'}:
        raise PermissionError('Authored solid repair requires TRELLIS code and only an explicit source choice')
    choice = (parameters or {}).get('solid_source', 'cleanup')
    if choice not in ('cleanup', 'current_solid'):
        raise ValueError('Unsupported solid repair source')
    if not isinstance(code, str) or not code.strip() or len(code.encode()) > 24000:
        raise ValueError('Authored solid repair requires 1..24000 bytes of sandbox code')
    source = state.latest('cleanup')
    if not source or source['status'] != 'accepted' or not source.get('files', {}).get(preparation.SOURCE):
        raise ValueError('Authored solid repair requires current accepted cleanup')
    evidence_ids = (plan or {}).get('evidence_ids', [])
    if source['id'] not in evidence_ids:
        raise ValueError('Authored solid plan must cite current accepted cleanup')
    from .candidate_review import evidence
    from .recovery_dispatch import preparation_evidence, technical_retry, technical_code_hash
    if technical_retry(state, stage, operation):
        previous = state.latest(stage)['solid_preparation_proposal']
        if (choice != 'cleanup' or previous.get('repair_source')
                or object_hash(code) != technical_code_hash(state, technical_retry(state, stage, operation))
                or not set(evidence_ids).issubset(technical_retry(state, stage, operation)['evidence'])):
            raise ValueError('Authored technical retry must retain its exact source, code and authorized evidence')
    if not preparation_evidence(state, dict(evidence_ids=evidence_ids, code_sha256=object_hash(code),
            solid_source=choice), operation='novel'):
        evidence(state, evidence_ids)
    proposal = dict(policy=preparation.binding(), authoring_policy=binding(), route='authored',
        source_attempt=source['id'], source_artifact=source['artifact_hash'],
        source_sha256=source['files'][preparation.SOURCE], evidence_ids=list(evidence_ids),
        code_sha256=object_hash(code), reason=(plan or {}).get('change', ''),
        protected_openings='Preserve source-supported openings and exterior features; agent review required')
    if choice == 'current_solid':
        selected = current_source(state)
        if not selected or selected['attempt'] not in evidence_ids:
            raise ValueError('Current-solid repair needs a reviewed current solid and explicit source evidence')
        verify_source(state, selected)
        proposal['repair_source'] = selected
    return {}, proposal


def current_source(state):
    attempt = state.latest('solid')
    if (not attempt or attempt['status'] not in ('rejected', 'invalidated')
            or not attempt.get('files', {}).get(preparation.OUTPUT)):
        return None
    return dict(run=str(state.directory.resolve()), attempt=attempt['id'],
        artifact_hash=attempt['artifact_hash'], mesh_sha256=attempt['files'][preparation.OUTPUT],
        relative_path=preparation.OUTPUT, input_path=REPAIR_INPUT,
        dependencies=copy.deepcopy(attempt['dependencies']))


def verify_source(state, source):
    from .contracts import contained_file
    if (source['run'] != str(state.directory.resolve()) or source['relative_path'] != preparation.OUTPUT
            or source['input_path'] != REPAIR_INPUT):
        raise PermissionError('Solid repair source must belong to this run and fixed authorized mesh path')
    attempt = next((row for row in state.data['attempts'] if row['id'] == source['attempt']), None)
    if (not attempt or attempt['stage'] != 'solid' or attempt['status'] not in ('rejected', 'invalidated')
            or attempt.get('artifact_hash') != source['artifact_hash']
            or attempt.get('files', {}).get(preparation.OUTPUT) != source['mesh_sha256']
            or attempt['dependencies'] != source['dependencies']
            or any(state.data['current'].get(stage) != identity for stage, identity in source['dependencies'].items())):
        raise ValueError('Solid repair source identity or accepted upstream changed')
    relative = Path('attempts') / attempt['id'] / 'workspace/cases' / state.spec['case_id'] / preparation.OUTPUT
    path = contained_file(state.directory, relative)
    if digest(path) != source['mesh_sha256']:
        raise ValueError('Solid repair source mesh changed')
    return path


def stage_source(backend, root, proposal):
    if not proposal or not proposal.get('repair_source'):
        return
    source = proposal['repair_source']
    path = verify_source(backend.state, source)
    target = root / REPAIR_INPUT
    if target.exists() or target.is_symlink():
        raise ValueError('A fresh dedicated solid repair input is required')
    backend.services.base.copy_tree(path, target)
    if digest(target) != source['mesh_sha256']:
        raise ValueError('Copied solid repair source changed')


def repair_option(state, option):
    if not enabled(state.spec) or not option or option.get('stage') != 'solid':
        return option
    result = copy.deepcopy(option)
    selected = current_source(state)
    result.update(parameters={'solid_source': 'current_solid' if selected else 'cleanup'},
        source_options=['cleanup', 'current_solid'] if selected else ['cleanup'],
        repair_source=selected, cleanup_attempt=(state.latest('cleanup') or {}).get('id'),
        source_choice_is_agent_owned=True, requires=INSTRUCTIONS)
    return result


def executed_code(proposal, receipt):
    if not proposal or proposal.get('authoring_policy') != binding():
        return True
    record = receipt.get('evidence', {}).get('solid_preparation', {})
    return record.get('effective_route') == 'authored' and record.get('proposal') == proposal


def technical_context(messages, state, role):
    if not enabled(state.spec) or not preparation.active(state) or role not in ('trellis', 'global'):
        return None
    attempt = state.latest('solid')
    if not attempt or attempt.get('status') != 'technical_blocked':
        return None
    import json
    from .recovery_dispatch import technical_retry, technical_trial_ids
    output = copy.deepcopy(messages)
    output[0]['content'] += '\n\n' + preparation.INSTRUCTIONS + '\n\n' + INSTRUCTIONS
    source = state.latest('cleanup')
    grant = technical_retry(state, 'solid', 'novel')
    output.append(dict(role='user', content=[dict(type='input_text', text=json.dumps(dict(
        solid_preparation_policy=preparation.binding(), source_attempt=source['id'] if source else None,
        source_sha256=source.get('files', {}).get(preparation.SOURCE) if source else None,
        incomplete_attempt=attempt['id'], artifact_hash=attempt.get('artifact_hash'),
        status='technical_blocked', geometry_verdict='not_established', visual_review_available=False,
        failure=attempt.get('receipt', {}).get('evidence', {}),
        exact_source_retry_authorized=bool(grant), original_trial_inputs=technical_trial_ids(state, role),
        instruction='This attempt stopped before completing independent inspection and comparison images. '
            'Missing comparisons are not a new geometric defect. Do not review or approve this incomplete '
            'artifact. Use the explicit operator technical retry if present; otherwise report the technical '
            'fault. The new successful output still needs its own bound comparisons and visual review.'),
        ensure_ascii=False))]))
    return output


def execute(settings, delegate):
    import numpy as np
    import trimesh
    from . import solid_preparation_worker as worker
    from .solid_local_mesh import boolean_usable
    root = Path(settings['root'])
    proposal = settings.get('solid_preparation') or {}
    if (proposal.get('authoring_policy') != binding() or proposal.get('policy') != preparation.binding()
            or proposal.get('route') != 'authored' or proposal.get('code_sha256') != object_hash(settings.get('code'))):
        raise ValueError('Authored solid job lost its bound code or proposal')
    source, target = root / preparation.SOURCE, root / preparation.OUTPUT
    if digest(source) != proposal['source_sha256']:
        raise ValueError('Authored solid source changed')
    if target.exists() or (root / worker.RECORD).exists():
        raise ValueError('Authored solid repair requires a fresh source-based workspace')
    selected = proposal.get('repair_source')
    if selected and (selected['input_path'] != REPAIR_INPUT or digest(root / REPAIR_INPUT) != selected['mesh_sha256']):
        raise ValueError('Bound current-solid input changed')
    admission = boolean_usable(*worker.load_mesh(root / REPAIR_INPUT if selected else source))
    if admission['boolean_usable'] and not selected:
        return worker.execute(settings, delegate)
    delegate(settings)
    if digest(source) != proposal['source_sha256']:
        raise ValueError('Authored execution modified protected cleanup')
    if selected and digest(root / REPAIR_INPUT) != selected['mesh_sha256']:
        raise ValueError('Authored execution modified protected current solid')
    vertices, faces = worker.load_mesh(target)
    scale = read(root / 'outputs/scale_then_axis_v1/observation/scale_only.json')['scale_mm_per_model_unit']
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Authored solid export requires a positive frozen scale')
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    mesh.apply_scale(scale * .001)
    model = root / 'models/A_solid_repaired_final.glb'
    model.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(model)
    record = dict(policy=preparation.binding(), proposal=proposal, source_sha256=digest(source),
        source_attempt=proposal['source_attempt'], requested_route='authored', effective_route='authored',
        source_admission=admission, status='prepared', visual_acceptance=False, automatic_fallback=False,
        result_sha256=digest(target), model_sha256=digest(model), fixed_scale_mm_per_model_unit=scale,
        GLB_units='metres', no_compaction=True)
    if selected:
        record.update(source_admission=None, repair_input_admission=admission)
    save(root / worker.RECORD, record)
    save(root / 'worker_result.json', dict(completed=True, result=dict(solid_preparation=record)))


def inspect(settings, delegate):
    from . import solid_preparation_worker as worker
    root = Path(settings['root'])
    record = read(root / worker.RECORD)
    if record.get('proposal', {}).get('authoring_policy') != binding():
        raise ValueError('Authored solid inspection lost its bound policy')
    if digest(root / 'models/A_solid_repaired_final.glb') != record['model_sha256']:
        raise ValueError('Authored solid export changed before inspection')
    source = record['proposal'].get('repair_source')
    if source and (source['input_path'] != REPAIR_INPUT or digest(root / REPAIR_INPUT) != source['mesh_sha256']):
        raise ValueError('Current-solid repair input changed before inspection')
    worker.inspect(settings, delegate)
    if source:
        from .solid_repair_evidence import render
        receipt = read(root / 'inspection/receipt.json')
        try:
            comparison = render(root, source)
            receipt['evidence']['solid_repair_comparison'] = comparison
            receipt['media'].extend(str(root / name) for name in comparison['images'])
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            receipt['evidence']['solid_repair_comparison_error'] = dict(category='evidence_delivery', reason=str(error))
        save(root / 'inspection/receipt.json', receipt)


@contextmanager
def scope(spec):
    if not enabled(spec):
        yield
        return
    import stage_worker
    import stability_solid_v1
    from .solid_preparation_worker import RECORD
    original = stage_worker.main
    original_compact = stability_solid_v1.compact_authored_solid
    finalized = {}

    def compact(root):
        root = Path(root).resolve()
        expected = finalized.get(root)
        if expected is None:
            return original_compact(root)
        record = read(root / RECORD)
        if record != expected or record.get('no_compaction') is not True:
            raise ValueError('Authored solid finalization record changed before outer postprocessing')
        for relative, key in ((preparation.SOURCE, 'source_sha256'),
                (preparation.OUTPUT, 'result_sha256'), ('models/A_solid_repaired_final.glb', 'model_sha256')):
            if digest(root / relative) != record[key]:
                raise ValueError('Authored solid finalized artifact changed before outer postprocessing')
        selected = record['proposal'].get('repair_source')
        if selected and digest(root / REPAIR_INPUT) != selected['mesh_sha256']:
            raise ValueError('Authored solid selected source changed before outer postprocessing')

    def main(settings):
        if settings.get('stage') != 'solid':
            return original(settings)
        if settings.get('operation') == 'novel':
            if settings.get('phase') == 'execute':
                result = execute(settings, original)
                root = Path(settings['root']).resolve()
                record = read(root / RECORD)
                if record.get('no_compaction') is not True:
                    raise ValueError('Bound authored execution must finalize without implicit compaction')
                finalized[root] = copy.deepcopy(record)
                return result
            if settings.get('phase') == 'inspect':
                return inspect(settings, original)
            raise ValueError('Authored solid requires separate execution and inspection')
        record = Path(settings['root']) / RECORD
        if settings.get('operation') == 'reinspect' and settings.get('phase') == 'inspect' and record.is_file():
            if read(record).get('proposal', {}).get('authoring_policy'):
                return inspect(settings, original)
        return original(settings)

    with patch.object(stage_worker, 'main', main), patch.object(stability_solid_v1, 'compact_authored_solid', compact):
        yield
