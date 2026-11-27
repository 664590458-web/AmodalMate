import copy
from pathlib import Path

from .storage import digest


POLICY = 'ranked_candidate_selection_v1'
COMPLETION_SCOPE = 'geometric_assembly_without_connection_classification_v1'
CONFIDENCE = {'high': 0, 'medium': 1, 'low': 2}
INSTRUCTIONS = '''Select the highest-confidence executable candidate supported by CURRENT visible evidence.
Confidence is ordinal, not a probability. Retain other plausible hypotheses; uniqueness and evidence-backed
rejection of every competitor are NOT prerequisites to attempting assembly. Candidate acceptance establishes
supported interface CORRESPONDENCE, not a dimensionally correct final fit. Rank eligible alternatives by
confidence, then comparable geometry evidence. A measured dimensional mismatch may enter LOCAL REPAIR
planning before trial assembly: retain its exact text in contradictions and add local_repair with its zero-based
contradiction_indices, current evidence_ids, proposed_change and preservation_basis; set deformation=local.
This is a supported repair hypothesis, NOT certification that the repair will succeed. Do not require an already
correct fit or a failed assembly attempt to open the repair proposal path. Do not classify unsupported interface
identity, destructive body changes, or other fatal counterevidence as repairable dimensional mismatches.
Unclassified contradictions and global deformation remain ineligible. Never erase measured counterevidence.
Accepted selected local_repair sets repair_requested and opens the EXISTING region/plan approval lifecycle;
major downstream_feedback still goes to global first. If pending, global resumes the specialist at repair;
no extra target_stage is needed. Propose the region, obtain original global approval, then repair and measure.
No edit, approval, reset of recovery limits, or final fit acceptance is granted by candidate selection itself.
If supplied, downstream_feedback.usability must agree: local_repair for a selected repair hypothesis.
Without local_repair, candidate acceptance permits an unverified rigid trial, not a claim that fit has passed.
If no distinguishing geometry evidence exists within a confidence tier, use ascending stable candidate ID,
state the ambiguity, and attempt that candidate without inventing evidence. Include ranking with candidate_ids,
comparison_evidence_ids and reason. Keep only the selected candidate in candidates.json; keep alternatives in
candidate_review. Do not automatically try all alternatives or grant extra attempts.
The authorized task is geometric assembly, NOT classification or certification of a mechanical joint type.
Do not classify fixed/revolute/prismatic joints, infer retention or mobility, or request diagnostics, consultation,
repair or upstream regeneration solely to establish those properties. candidate_review has no connection_type
or trial_hypothesis field. Select supported participating surfaces/holes and an executable geometric placement.
Existing methods may discuss mechanical types; reuse their applicable geometry procedures without importing
their type-certification requirements. Method bodies and retrieval order remain unchanged.
attachment_type remains an executor family, not a mechanical classification. Multiple interface constraints
require visible geometric support; do not constrain every nearby hole without evidence.
Keep connection_plan for measurable geometric interface requirements and their current evidence/measurement IDs;
its legacy name does not require a joint-type hypothesis. Existing acceptance registration, targeted wrong-pose
controls, current hashes, units, B/GT isolation, body preservation, collision/contact/alignment, rigid pose and
export checks remain mandatory. Do not replace measured interface compatibility with merely low collision.
At assembly review target_fit evaluates these geometric requirements and actual views. At final handoff
goal_coverage and unresolved_critical concern required GEOMETRIC checks, not unknown connection type.
When those checks pass, approve the existing handoff even without mechanical classification. A failed check,
missing artifact, stale evidence, unsupported correspondence or known destructive geometry still prevents completion.
Complete means the geometric workflow and its reviews finished with an inspectable result; human review of
assembly correctness remains separate. Never claim mechanical semantics or GT correctness were certified.
Global must verify current artifact-bound geometry and candidate reviews. Do not access hidden GT.'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)), completion_scope=COMPLETION_SCOPE)


def enabled(state):
    value = getattr(state, 'spec', {}).get(POLICY)
    if value is None:
        return False
    if value != binding():
        raise ValueError('Candidate selection requires its exact frozen binding')
    from .continuation import enabled as continuation_enabled
    if continuation_enabled(state):
        raise ValueError('Do not combine independent candidate selection with the broader assembly extension')
    return True


def schema():
    import geometry_candidate_v1 as legacy
    import workflow_contracts_v1 as contracts
    result = copy.deepcopy(legacy.CANDIDATE_REVIEW)
    alternative = result['properties']['alternatives']['items']
    alternative['properties'].pop('connection_type')
    alternative['required'].remove('connection_type')
    alternative['properties']['contradictions']['description'] = (
        'Retain measured counterevidence verbatim. Only dimensional mismatches explicitly indexed by '
        'local_repair may proceed to repair planning; all remaining contradictions exclude selection. '
        'Unsupported correspondence or destructive/global changes are not repairable dimension mismatches.')
    alternative['properties']['local_repair'] = contracts.closed(dict(
        contradiction_indices=contracts.field('array', minItems=1, uniqueItems=True,
            items=contracts.field('integer', minimum=0)),
        evidence_ids=copy.deepcopy(legacy.IDS),
        proposed_change=copy.deepcopy(legacy.TEXT), preservation_basis=copy.deepcopy(legacy.TEXT)))
    alternative['properties']['local_repair']['description'] = (
        'Optional evidence-backed LOCAL DIMENSION repair hypothesis, not permission to edit or final fit. '
        'Index only dimensional mismatches in contradictions (zero-based); explain the proposed local change '
        'and why the supported interface and main body can be preserved. Region approval remains mandatory.')
    disposition = alternative['properties']['disposition']['enum']
    if 'alternative' not in disposition:
        disposition.append('alternative')
    result['properties']['ranking'] = contracts.closed(dict(
        candidate_ids=contracts.field('array', items=contracts.NONEMPTY, minItems=1, maxItems=4, uniqueItems=True),
        comparison_evidence_ids=contracts.field('array', items=contracts.NONEMPTY, maxItems=8, uniqueItems=True),
        reason=contracts.field('string', minLength=12, maxLength=1600)))
    result['required'].append('ranking')
    return result


def validate(state, report):
    import workflow_contracts_v1 as contracts
    from .candidate_review import evidence
    contracts.validate(report, schema(), 'candidate_review')
    actual = (state.latest('candidates') or {}).get('receipt', {}).get('evidence', {}).get('candidates', [])
    if len(actual) != 1 or actual[0]['id'] != report['selected_id']:
        raise ValueError('Only the selected candidate may be frozen for this attempt')
    alternatives = report['alternatives']
    if len({row['id'] for row in alternatives}) != len(alternatives):
        raise ValueError('Candidate hypotheses need distinct stable IDs')
    selected = [row for row in alternatives if row['disposition'] == 'selected']
    if len(selected) != 1 or selected[0]['id'] != report['selected_id']:
        raise ValueError('Exactly one supported hypothesis must be selected')
    for row in alternatives:
        evidence(state, row['evidence_ids'])
        repair = row.get('local_repair')
        if repair is not None:
            if row['deformation'] != 'local':
                raise ValueError('A dimensional repair hypothesis requires local, not global or no deformation')
            if any(index >= len(row['contradictions']) for index in repair['contradiction_indices']):
                raise ValueError('Local repair must reference actual dimensional contradictions without removing them')
            evidence(state, repair['evidence_ids'])
        elif row['disposition'] != 'rejected' and row['deformation'] == 'local':
            raise ValueError('A local deformation needs an evidence-backed local_repair hypothesis')
    eligible = {row['id']: row for row in alternatives if row['disposition'] != 'rejected'
        and len(row['contradictions']) == len(row.get('local_repair', {}).get('contradiction_indices', []))
        and row['deformation'] != 'global'}
    ranking = report['ranking']
    ordered = ranking['candidate_ids']
    if set(ordered) != set(eligible) or ordered[0] != report['selected_id']:
        excluded = {row['id']: dict(disposition=row['disposition'], contradictions=row['contradictions'],
            deformation=row['deformation']) for row in alternatives if row['id'] not in eligible}
        raise ValueError('Candidate eligibility/ranking mismatch: eligible_ids=' + str(sorted(eligible)) +
            '; submitted_ranking=' + str(ordered) + '; selected_id=' + report['selected_id'] +
            '; excluded=' + str(excluded) + '. Nonempty contradictions, rejected disposition or global '
            'deformation exclude a candidate unless every contradiction is an explicitly evidenced local '
            'dimensional mismatch (global deformation and rejected disposition are never eligible). '
            'Rank supported correspondences first; retain mismatches and use local_repair for repair planning. '
            'Do not erase counterevidence or relabel fatal identity/body conflicts as dimensional repairs.')
    levels = [CONFIDENCE[eligible[identity]['confidence']] for identity in ordered]
    if levels != sorted(levels):
        raise ValueError('Choose the highest-confidence executable candidate first')
    if ranking['comparison_evidence_ids']:
        evidence(state, ranking['comparison_evidence_ids'])
    elif ordered != sorted(eligible, key=lambda identity: (CONFIDENCE[eligible[identity]['confidence']], identity)):
        raise ValueError('Without distinguishing evidence, break confidence ties by stable candidate ID')
    if report['distinguishing_evidence_ids']:
        evidence(state, report['distinguishing_evidence_ids'])


def selected_repair(report):
    chosen = next(row for row in report['alternatives'] if row['id'] == report['selected_id'])
    return chosen.get('local_repair')


def validate_feedback(report, feedback):
    if feedback is None:
        return
    needs_repair = selected_repair(report) is not None
    if needs_repair != (feedback.get('usability') == 'local_repair'):
        raise ValueError('Candidate local_repair and downstream_feedback.usability must agree before acceptance')


def route_after_review(state, attempt, result):
    if result.get('status') != 'accepted':
        return
    record = attempt['candidate_review']
    repair = selected_repair(record['report'])
    record['acceptance_scope'] = 'interface_correspondence'
    record['fit_status'] = 'requires_local_repair' if repair is not None else 'unverified_rigid_trial'
    if repair is not None:
        state.data['repair_requested'] = True
        result.update(next_stage='repair', requires_region_and_plan_approval=True, geometry_edit_authorized=False)
    result.update(candidate_acceptance_scope=record['acceptance_scope'], fit_status=record['fit_status'])


def require_final_geometry(state):
    from . import assembly_display
    if assembly_display.enabled(state):
        attempt = state.latest('assembly') or {}
        record = attempt.get('visual_review')
        if attempt.get('status') != 'accepted' or not record:
            raise ValueError('Final display completion requires current specialist visual acceptance')
        if assembly_display.validate_visual(state, attempt, record['report'], True) != record:
            raise ValueError('Current visual review binding changed')
        return
    if not enabled(state):
        return
    attempt = state.latest('assembly') or {}
    if (attempt.get('status') != 'accepted' or attempt.get('receipt', {}).get('hard_pass') is not True
            or 'outputs/stage_assembly/assembly.glb' not in attempt.get('files', {})):
        raise ValueError('Final geometric completion requires accepted numeric checks and a recorded assembly artifact')


def completion_record(state):
    if not enabled(state):
        return None
    require_final_geometry(state)
    return dict(scope=COMPLETION_SCOPE, connection_type_evaluated=False,
        mechanical_semantics_certified=False, geometric_checks_passed=True, human_correctness_review='pending',
        assembly_artifact_hash=state.latest('assembly')['artifact_hash'])


def authored_instructions(source):
    replacements = {
        'The goal is correct meaningful A/B connection, not merely low collision and surface contact, and not exact hidden-GT restoration.':
            'The goal is a supported geometric A/B assembly with measured interface compatibility, not joint-type classification or hidden-GT restoration.',
        'Do not silently replace an unmeasured required relation with a disclaimer and request complete.':
            'Do not omit a required geometric measurement; mechanical type, retention and mobility are outside this task.',
        'Choose wrong correspondence/tangential shifts/wrong rotation that test the missing connection, not only separated bodies.':
            'Choose wrong correspondence/tangential shifts/wrong rotation that test the measured geometric interface, not only separated bodies.',
        'reason:<specific explanation of why the observed A/B relationship is covered>':
            'reason:<specific explanation of why the measured geometric interface requirements are covered>',
        'If a necessary relation is missing or an unresolved functional connection remains, reject/rollback to assembly with a specific directive to implement it.':
            'Reject missing or failed necessary geometric checks. Unknown mechanical classification is not a rejection or recovery reason; do not spend further calls attempting to resolve it.',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Cannot safely replace the bound connection-classification instruction')
        source = source.replace(old, new)
    return source


def stage_instructions(source):
    replacements = {
        'After joint candidates are accepted, try rigid assembly with the accepted original solid first.':
            'After candidate correspondence acceptance, use the existing local repair proposal path when '
            'the selected candidate declares local_repair; otherwise try rigid assembly with the accepted '
            'original solid. A known dimensional mismatch does not require a failed rigid trial first.',
        'To enter actual repair, escalate with current evidence; global can rollback to repair.':
            'An accepted local_repair candidate already requests the repair stage; any pending major feedback '
            'still needs global resume before the specialist can propose a region. On the original-source '
            'branch, escalate with current evidence and use the available explicit repair entry. '
            'Neither path authorizes geometry edits before region and plan approval.',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Cannot safely replace the bound candidate/repair stage instruction')
        source = source.replace(old, new)
    return source


def enrich(messages, state):
    if not enabled(state):
        return messages
    import geometry_candidate_v1 as legacy
    old = legacy.INSTRUCTIONS
    start = old.index('ASSEMBLY: attachment_type')
    replacement = old[:start].replace('evidence-ranked connection selection', 'evidence-ranked interface selection') + INSTRUCTIONS + '\n'
    if old not in messages[0]['content']:
        raise ValueError('Cannot replace the bound candidate uniqueness instructions safely')
    output = copy.deepcopy(messages)
    output[0]['content'] = output[0]['content'].replace(old, replacement)
    import authored_acceptance_v1 as authored
    if authored.INSTRUCTIONS in output[0]['content']:
        output[0]['content'] = output[0]['content'].replace(authored.INSTRUCTIONS, authored_instructions(authored.INSTRUCTIONS))
    import stage_workflow_v1 as stages
    if stages.INSTRUCTIONS in output[0]['content']:
        output[0]['content'] = output[0]['content'].replace(stages.INSTRUCTIONS, stage_instructions(stages.INSTRUCTIONS))
    return output
