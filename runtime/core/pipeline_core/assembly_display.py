import copy
from pathlib import Path

from .storage import digest


POLICY = 'assembly_display_review_v1'
CRITERIA = ('placement', 'no_obvious_floating', 'no_obvious_misalignment',
    'no_obvious_penetration', 'key_interfaces_open', 'main_shape_preserved')
IMAGES = ('inspection/assembly_views.jpg', 'inspection/interface_views.jpg')
MODEL = 'outputs/stage_assembly/assembly.glb'
INSTRUCTIONS = '''ASSEMBLY DISPLAY REVIEW is the bound completion standard for assembly and its global
handoff. The goal is an understandable, visually plausible assembly, NOT machining precision or GT equality.
Keep candidate identity, current source hashes, finite rigid pose, usable meshes, unchanged B and export integrity.
After pose execution inspect the current overall multi-view AND interface close-up sheets. Judge reasonable
placement, no obvious floating/misalignment/penetration, open key interfaces and preserved main shape.
Review each criterion with actual visible observations; unknown/occluded evidence cannot be marked clear.
Obtain a targeted view/check if needed, or report unresolved. Known visible defects block completion.
Tiny gaps, overlap volumes, near-zero angles, exact contact equations and floating-point residuals are OUT OF
SCOPE: not pass conditions, warnings, mandatory diagnostics or future repair tasks. Numerical tools may help
pose construction or explain a concrete visible concern; do not register a precision acceptance program or
run counterexamples merely to prove numerical compliance. An invalid repaired-face correspondence is a
measurement/binding problem, not proof of defective geometry and not a reason to regenerate upstream.
Submit visual_review at review_stage, then the global role independently submits acceptance_review using
the same visual schema and current artifact_hash. Both reviews bind actual current images and model hashes.
Technical admission is NOT visual acceptance. No automatic pass, no joint-type certification, no GT access.
Choose one evidence-supported pose for a trial (poses.json, one candidate); alternatives remain available
under existing recovery limits, without numerical exhaustive search. Other stage policies remain unchanged.'''


def binding():
    folder = Path(__file__).parent
    return dict(version=POLICY, scope='assembly_and_final_handoff',
        files={name: digest(folder / name) for name in
            ('assembly_display.py', 'assembly_display_worker.py')})


def enabled(state):
    spec = state if isinstance(state, dict) else state.spec
    value = spec.get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Assembly display policy requires its exact frozen implementation')
    return True


def active(state):
    if not enabled(state):
        return False
    pending = state.data.get('pending') or {}
    return (pending.get('stage', pending.get('from_stage')) or state.next_stage()) == 'assembly'


def bind_spec(spec):
    result = copy.deepcopy(spec)
    result[POLICY] = binding()
    return result


def schema(state=None):
    import workflow_contracts_v1 as contracts
    field = contracts.field
    observation = contracts.closed(dict(status=field('string', enum=['clear', 'defect', 'unresolved']),
        observation=contracts.NONEMPTY))
    result = contracts.closed(dict(artifact_hash=contracts.NONEMPTY,
        visual_evidence=field('array', items=field('string', enum=list(IMAGES)),
            minItems=2, maxItems=2, uniqueItems=True),
        criteria=contracts.closed({name: copy.deepcopy(observation) for name in CRITERIA}),
        unresolved_material=field('array', items=contracts.NONEMPTY), reason=contracts.NONEMPTY))
    if state is not None:
        from .staged_repair import visual_schema
        result = visual_schema(state, result)
    return result


def action_schema(state, role, action, result):
    if not active(state):
        return result
    result = copy.deepcopy(result)
    fields = result['properties']
    if action == 'review_stage':
        fields['visual_review'] = schema(state)
        result['required'].append('visual_review')
        fields.pop('comparison', None)
        result['required'] = [name for name in result['required'] if name != 'comparison']
        fields['verdicts']['properties']['target_fit']['description'] = 'Visible assembly suitability, not precision certification.'
    elif action == 'approve_handoff':
        fields['acceptance_review'] = schema(state)
        result['required'] = sorted(set(result['required'] + ['acceptance_review']))
    elif action == 'execute_stage':
        fields['operation'] = dict(type='string', enum=['novel'])
        fields['code'] = dict(type='string', minLength=1)
        result['required'] = sorted(set(result['required'] + ['operation', 'code']))
    elif action == 'work_bundle':
        fields['template']['enum'] = [name for name in fields['template']['enum'] if name != 'register_and_execute']
        fields.pop('registration', None)
        fields.pop('execution', None)
    return result


def validate_visual(state, attempt, report, accepting):
    import workflow_contracts_v1 as contracts
    from PIL import Image
    contracts.validate(report, schema(state), 'visual_review')
    if report['artifact_hash'] != attempt['artifact_hash']:
        raise ValueError('Visual review belongs to a different artifact version')
    root = Path(state.directory) / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
    bindings = {}
    for name in (MODEL, *IMAGES):
        path = root / name
        expected = attempt.get('files', {}).get(name)
        if not expected or path.is_symlink() or not path.is_file() or digest(path) != expected:
            raise ValueError('Current display evidence missing or changed: ' + name)
        if name in IMAGES:
            with Image.open(path) as image:
                image.verify()
        bindings[name] = expected
    receipt = attempt['receipt']
    if receipt.get('display_policy') != binding():
        raise ValueError('Visual review cannot override a legacy numeric receipt')
    if accepting and (receipt.get('hard_pass') is not True or report['unresolved_material']
            or any(row['status'] != 'clear' for row in report['criteria'].values())):
        raise ValueError('Technical failure, visible defect or missing visual evidence blocks completion')
    from .staged_repair import verify_post
    verify_post(state, attempt, report, accepting)
    return dict(report=copy.deepcopy(report), files=bindings, artifact_hash=attempt['artifact_hash'],
        policy=binding(), precision_certified=False, gt_used=False)


def review(state, role, token, verdicts, reason, symptoms, report):
    state.authorize(role, 'assembly')
    attempt = state.latest('assembly')
    if attempt['status'] != 'awaiting_review' or token != attempt['artifact_hash']:
        raise ValueError('Current awaiting-review assembly token required')
    if set(verdicts) != {'target_fit'} or type(verdicts['target_fit']) is not bool:
        raise ValueError('Review the exact target_fit rubric with a boolean')
    accepting = verdicts['target_fit']
    record = validate_visual(state, attempt, report, accepting)
    attempt['status'] = 'accepted' if accepting else 'rejected'
    attempt['visual_review'] = record
    attempt['review'] = dict(verdicts=verdicts, reason=reason, symptoms=symptoms,
        acceptance_scope=POLICY, precision_certified=False)
    attempt['receipt']['review_status'] = attempt['status']
    from . import collaboration
    repair = None if attempt.get('geometry_source') else state.latest('repair')
    rows = state.data.setdefault('versions', [])
    version = dict(id='version_%03d' % len(rows), basis=collaboration.basis(state),
        assembly_attempt=attempt['id'], assembly_hash=attempt['artifact_hash'],
        repair_attempt=repair['id'] if repair else None, repair_hash=repair['artifact_hash'] if repair else None,
        repair_assessment=copy.deepcopy(repair.get('repair_assessment')) if repair else None,
        geometry_source=copy.deepcopy(attempt.get('geometry_source')),
        metrics=dict(technical_admission=attempt['receipt']['hard_pass'], precision_certified=False),
        comparison=dict(structure='preserved' if accepting else 'unverified',
            fit='visual_only', reason=reason, acceptance_scope=POLICY),
        eligible=accepting, disposition='alternative')
    rows.append(version)
    attempt['version_id'] = version['id']
    if accepting:
        state.data['pending'] = dict(kind='handoff', owner=role, attempt=attempt['id'], stage='assembly')
    state.commit()
    return dict(status=attempt['status'], hard_pass=attempt['receipt']['hard_pass'], acceptance_scope=POLICY)


def goal_review(state, role, accepted, report):
    pending = state.data.get('pending') or {}
    if role != 'global' or pending.get('kind') != 'handoff' or pending.get('stage') != 'assembly':
        raise PermissionError('Only global can perform the current assembly handoff')
    attempt = state.latest('assembly')
    if accepted:
        previous = attempt.get('visual_review')
        if attempt['status'] != 'accepted' or not previous:
            raise ValueError('Specialist visual acceptance is required first')
        current = validate_visual(state, attempt, previous['report'], True)
        if current != previous:
            raise ValueError('Specialist visual evidence binding changed')
        attempt['acceptance_goal_review'] = validate_visual(state, attempt, report, True)
    elif report is not None:
        attempt['acceptance_goal_review'] = validate_visual(state, attempt, report, False)


def completion_record(state):
    attempt = state.latest('assembly')
    if attempt.get('status') != 'accepted' or not attempt.get('acceptance_goal_review'):
        raise ValueError('Both current visual reviews are required for display completion')
    from . import staged_repair
    if staged_repair.enabled(state):
        for name in ('visual_review', 'acceptance_goal_review'):
            previous = attempt.get(name)
            if not previous or validate_visual(state, attempt, previous['report'], True) != previous:
                raise ValueError('Completion requires unchanged specialist and global deferred-check evidence')
    return dict(scope=POLICY, visual_assembly_accepted=True, precision_certified=False,
        mechanical_semantics_certified=False, gt_equivalence_certified=False,
        assembly_artifact_hash=attempt['artifact_hash'])


def rewrite_rules(text, state):
    if not active(state):
        return text
    import authored_acceptance_v1 as authored
    from .candidate_selection import authored_instructions, INSTRUCTIONS as candidate_rules
    for source in (authored.INSTRUCTIONS, authored_instructions(authored.INSTRUCTIONS)):
        text = text.replace(source, INSTRUCTIONS)
    precision = candidate_rules[candidate_rules.index('Keep connection_plan for measurable geometric interface requirements'):]
    text = text.replace(precision, 'Keep current candidate/source identity and B/GT isolation. '
        'Assembly and final handoff use the explicit display review schema, not precision measurement coverage.')
    replacements = {
        'Global reviews handoffs, edit regions and cross-stage causes; it cannot edit geometry, override failed numeric checks, or weaken thresholds.':
            'Global reviews handoffs, edit regions and cross-stage causes; it cannot edit geometry or waive technical admission or visible material defects. Other stages retain their numeric criteria.',
        'The card does not grant B access or supersede numeric checks.':
            'The card does not grant B access or supersede the bound stage acceptance policy.',
        'Keep supported facts separate from hypotheses; source units and collision/contact/export checks remain mandatory.':
            'Keep supported facts separate from hypotheses; source units, export integrity and visual collision/contact review remain mandatory at assembly.',
        'Original independent collision, contact, rigid-pose, export and final global checks remain mandatory.':
            'Original source binding, rigid-pose/export integrity and final visual global review remain mandatory; no precision collision/contact gate.',
        'Each original authorization and numeric check still runs.':
            'Each original authorization and applicable stage-policy check still runs.',
        'This is not automatic acceptance or a new tolerance: retain the normal review and every existing threshold. Real deformation, material removal/addition, scale or topology changes, collision and failed numeric checks remain subject to their original checks; "small" or "looks fine" alone does not establish roundoff. If existing evidence does not establish numerical noise, investigate the actual discrepancy without assuming preservation.':
            'Outside assembly, existing roundoff and numerical policies remain in force. At assembly, do not require proof of floating-point equivalence or attach residual warnings. Technical source/export integrity and visible shape/placement review still apply.',
        'Existing independent inspection, protected MM pixels, immutable B, hidden-GT isolation, role ownership, numeric checks and final assembly acceptance remain mandatory.':
            'Existing independent technical inspection, protected MM pixels, immutable B, hidden-GT isolation, role ownership and final visual assembly acceptance remain mandatory; numerical gates apply only to other stages.',
        'Full current selected/exported assembly checks, negative controls and role/global review still run; cache hits are not new progress.':
            'Current selected/exported technical integrity and role/global visual reviews still run. Precision negative controls are not required; cache hits are not new progress.',
        'Cannot approve failed numeric checks': 'Cannot approve failed technical admission or visible defects',
        'All original quantitative checks, qualitative structure review, role restrictions and retention remain in force.':
            'Technical integrity, visible structure review, role restrictions and retention remain in force; assembly precision checks are out of scope.',
        'Final acceptance still requires measured interface, pose, collision, preservation and export checks.':
            'Final assembly acceptance uses the bound visual review and technical integrity checks.',
    }
    for before, after in replacements.items():
        text = text.replace(before, after)
    start = 'Enabled v1 assembly review additionally requires comparison:'
    end = 'No latest-is-best default.'
    if start in text:
        begin = text.index(start)
        finish = text.index(end, begin) + len(end)
        text = text[:begin] + ('Assembly review uses visual_review, not the legacy precision comparison. '
            'At final handoff submit acceptance_review with current images and version_choice=prefer_current '
            'only when the visible criteria pass; otherwise reject or keep an alternative.') + text[finish:]
    if INSTRUCTIONS not in text:
        text += '\n' + INSTRUCTIONS
    return text


def review_packet(state, packet):
    if not active(state):
        return packet
    result = copy.deepcopy(packet)
    result['review_readiness'] = dict(policy=POLICY, automatic_acceptance=False,
        required='Current overall/interface views, technical admission and explicit visual review')
    result['pending_rechecks'] = []
    result['fixed_diagnostics'] = dict(required=False,
        use='Target only an actual visible concern or missing evidence; no precision certification')
    result['historical_defect_scope'] = ('Recorded measurements are not automatic final obligations. '
        'Evaluate whether an actual visible material defect remains; do not invent one from numeric residuals.')
    return result


def enrich(messages, state):
    if not active(state):
        return messages
    result = copy.deepcopy(messages)
    result[0]['content'] = rewrite_rules(result[0]['content'], state)
    return result
