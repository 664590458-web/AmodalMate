import copy
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from .storage import digest, read, save


POLICY = 'agent_led_quality_review_v1'
INSTRUCTIONS = '''AGENT-LED QUALITY REVIEW (version-bound): hard_pass means technical admission,
not geometric quality. Keep existing specialist visual reviews and existing global handoffs; no extra
review role or routine review round. Review current images independently, including corrected MM results.
Already repaired, better than before, or a downstream stage may fix it are NOT acceptance reasons.
Use real measurements as evidence, not automatic quality vetoes. Explain material image/measurement conflicts.
For repair geometry_review, metric_ids are optional. Cited metrics must be current, valid and honestly
reported, but their legacy passed flags/normalized thresholds do not decide quality. Review current
before/after images and body/opening preservation. Explicit defects or unresolved judgments cannot pass.
Candidate acceptance establishes an evidence-backed interface hypothesis, not final dimensional fit;
retain supported locally repairable differences and ranked selection, without joint-type certification.
Technical failures, invalid sources, missing views, invalid geometry or exports, B changes, nonpositive scale,
invalid rigid transforms, authorization-region violations and resource/recovery limits cannot be waived.
Approved material/displacement/protected-region budgets are authorization constraints, not fit scores;
request renewed approval if needed. Keep solidification and Boolean tool validity requirements.
Global chooses repair, redo, responsible-stage rollback or stop; no mandatory repair before rollback.
'''


def binding():
    return dict(version=POLICY, implementation_sha256=digest(Path(__file__)))


def enabled(value):
    spec = getattr(value, 'spec', value)
    if POLICY not in spec:
        return False
    if spec[POLICY] != binding():
        raise ValueError('Agent quality policy differs from frozen binding')
    return True


def enrich(messages, state):
    if not enabled(state) or 'rule_delivery_v1' in state.spec:
        return messages
    result = copy.deepcopy(messages)
    result[0]['content'] = rewrite_rules(result[0]['content'], state)
    return result


def rewrite_rules(text, state):
    if not enabled(state):
        return text
    from .candidate_review import INSTRUCTIONS as legacy
    import review_efficiency_v1 as efficiency
    instructions = text.replace(legacy, '')
    for start in ('At review_stage for trellis/solid/repair provide geometry_review',
            'At review_stage for trellis/repair provide geometry_review'):
        while start in instructions:
            before, remainder = instructions.split(start, 1)
            end = 'No new manufacturing precision.'
            if end not in remainder:
                raise ValueError('Cannot scope frozen numeric quality instructions')
            instructions = before + 'Use the bound stage-specific visual review schema.\n' + remainder.split(end, 1)[1]
    if efficiency.INSTRUCTIONS in instructions:
        start = efficiency.INSTRUCTIONS.index('raw_admission is NOT final geometric acceptance.')
        end = efficiency.INSTRUCTIONS.index('Keep stable defect IDs across attempts.')
        replacement = ('Use the advertised stage-specific visual review schema. Current measured values '
            'are evidence, not compulsory numerical closure certificates. Known actual defects still '
            'require an evidence-bound judgment; never silently discard them.\n')
        instructions = instructions.replace(efficiency.INSTRUCTIONS,
            efficiency.INSTRUCTIONS[:start] + replacement + efficiency.INSTRUCTIONS[end:])
    instructions = instructions.replace('Other stages retain their existing numeric review contracts.',
        'Other stages retain technical admission; quality measurements assist the existing agent review.')
    if INSTRUCTIONS not in instructions:
        instructions += '\n' + INSTRUCTIONS
    return instructions


def action_schema(state, role, action, result):
    if not enabled(state):
        return result
    result = copy.deepcopy(result)
    if action == 'review_stage' and state.next_stage() == 'repair':
        from .candidate_review import GEOMETRY_REVIEW
        result['properties']['geometry_review'] = copy.deepcopy(GEOMETRY_REVIEW)
        result['properties']['geometry_review']['description'] = (
            'Independent visual judgment supported by optional current measurements; quality residuals '
            'are advisory. Preserve authorization checks and report defects/unresolved categories honestly.')
    return result


def validate_geometry(state, report, accepting):
    import workflow_contracts_v1 as contracts
    from . import candidate_review as reviews
    contracts.validate(report, reviews.GEOMETRY_REVIEW, 'geometry_review')
    reference = state.latest('mm')
    if not reference or reference['status'] != 'accepted' or report['reference_mm'] != reference['id']:
        raise ValueError('Geometry review must compare current accepted MM')
    categories = {row['category']: row for row in report['categories']}
    if set(categories) != set(reviews.CATEGORIES):
        raise ValueError('Cover each geometry category exactly once')
    attempt = state.latest('repair')
    for row in categories.values():
        reviews.evidence(state, row['evidence_ids'])
        measured = reviews.metrics(state, attempt, row['evidence_ids']) if row['metric_ids'] else {}
        if any(identity not in measured for identity in row['metric_ids']):
            raise ValueError('Cited metric is absent, stale or unauthorized')
    if accepting and (report['unresolved_critical'] or report['preservation'] != 'preserved'
            or any(row['status'] in ('fail', 'unresolved') for row in categories.values())
            or any(categories[name]['status'] != 'pass' for name in ('main_shape', 'preservation'))):
        raise ValueError('Explicit defect or unresolved judgment cannot be accepted')
    if accepting:
        if any(attempt['id'] not in categories[name]['evidence_ids'] for name in ('main_shape', 'preservation')):
            raise ValueError('Current before/after artifact must support preservation and main shape')
        verify_repair_views(state, attempt)


def verify_repair_views(state, attempt):
    root = state.directory / 'attempts' / attempt['id'] / 'workspace/cases' / state.spec['case_id']
    receipt = attempt['receipt']
    comparison = receipt.get('repair_comparison', {})
    before = 'inputs/comparison_before.npz' if comparison.get('baseline_source') == 'retained_version' else 'outputs/solid_repair_final/raw.npz'
    for name, key in ((before, 'baseline_sha256'), ('outputs/stage_repair/repaired.npz', 'after_sha256')):
        source = root / name
        if (not source.is_file() or source.is_symlink() or comparison.get(key) != digest(source)
                or attempt.get('files', {}).get(name) != digest(source)):
            raise ValueError('Repair comparison source is missing or stale: ' + name)
    path = Path(comparison.get('same_camera_comparison', ''))
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError('Current repair before/after views are missing')
    relative = str(path.relative_to(root.resolve()))
    if attempt.get('files', {}).get(relative) != digest(path):
        raise ValueError('Repair comparison is not bound to current artifact')
    from PIL import Image
    with Image.open(path) as image:
        image.verify()


def classify_receipt(receipt, stage):
    return _classify_receipt(receipt, stage, binding())


def _classify_receipt(receipt, stage, verified_policy):
    result = copy.deepcopy(receipt)
    checks = result.get('checks', {})
    if not checks or any(type(value) is not bool for value in checks.values()):
        raise ValueError('Technical inspection requires explicit boolean checks')
    advisory = {}
    if stage == 'repair' and 'validated_repair' in checks:
        if 'independent_repair_region' not in checks or 'agent_quality_valid_mesh' not in checks:
            raise ValueError('Repair cannot separate quality without independent technical/region checks')
        advisory['legacy_results_passed'] = checks.pop('validated_repair')
    authorization = {key: checks.pop(key) for key in tuple(checks) if key in (
        'independent_repair_region', 'measured_structure_preservation')}
    result.update(technical_admission=dict(checks=checks, passed=all(checks.values())),
        operation_authorization=dict(checks=authorization, passed=all(authorization.values())),
        quality_evidence=dict(legacy_flags=advisory, automatic_verdict=False),
        hard_pass=all(checks.values()), quality_review_policy=copy.deepcopy(verified_policy),
        geometry_quality_status='awaiting_agent_review')
    return result


def review_admissible(receipt):
    if receipt.get('quality_review_policy') != binding():
        raise ValueError('Inspection lacks the bound agent quality separation')
    technical, authorization = receipt['technical_admission'], receipt['operation_authorization']
    for group in (technical, authorization):
        if any(type(value) is not bool for value in group['checks'].values()):
            raise ValueError('Invalid admission checks')
        if group['passed'] is not all(group['checks'].values()):
            raise ValueError('Inconsistent admission receipt')
    if receipt['hard_pass'] is not technical['passed']:
        raise ValueError('hard_pass must describe technical admission only')
    return technical['passed'] and authorization['passed']


def review_packet(state, packet):
    if not enabled(state) or packet.get('stage') != 'repair':
        return packet
    result = copy.deepcopy(packet)
    result['legacy_measurement_readiness'] = result.pop('review_readiness', {})
    result['review_readiness'] = dict(policy=binding(), judgment='agent_visual_with_optional_measurements',
        quality_thresholds_gate=False, technical_and_authorization_checks_gate=True)
    for row in result.get('pending_rechecks', []):
        row['must_measure_current_artifact'] = False
        row['must_review_current_evidence'] = True
    return result


def stage_review(state, record, attempt):
    state.data.setdefault('workflow', {}).setdefault(POLICY, {})['pending_review'] = dict(
        attempt=attempt['id'], artifact_hash=attempt['artifact_hash'], record=copy.deepcopy(record))
    state.commit()


def recover_review(state):
    if not enabled(state):
        return
    store = state.data.get('workflow', {}).get(POLICY, {})
    pending = store.get('pending_review')
    if not pending:
        return
    attempt = next((row for row in state.data['attempts'] if row['id'] == pending['attempt']), None)
    if not attempt or attempt['artifact_hash'] != pending['artifact_hash']:
        raise ValueError('Interrupted quality review source changed; reconcile without replay')
    if attempt['status'] in ('accepted', 'rejected'):
        attempt['geometry_review'] = dict(report=pending['record']['report'], artifact_hash=attempt['artifact_hash'],
            verdict=attempt['status'], version='geometry_candidate_v1', review_level='agent_led_quality')
        store.pop('pending_review')
        state.commit()


@contextmanager
def worker_scope(spec):
    if not enabled(spec):
        yield
        return
    verified_policy = copy.deepcopy(spec[POLICY])
    import stage_worker
    original = stage_worker.main

    def inspect(settings):
        result = original(settings)
        if settings.get('phase') == 'inspect':
            root = Path(settings['root'])
            path = root / 'inspection/receipt.json'
            receipt = read(path)
            if settings['stage'] == 'repair':
                from checks import mesh_evidence
                destination = root / 'inspection/agent_quality_mesh'
                destination.mkdir(parents=True, exist_ok=True)
                technical = mesh_evidence(root / 'outputs/stage_repair/repaired.npz',
                    root, destination, native_frame=True)
                receipt['checks']['agent_quality_valid_mesh'] = True
                receipt.setdefault('evidence', {})['agent_quality_mesh'] = technical
            save(path, _classify_receipt(receipt, settings['stage'], verified_policy))
        return result

    with patch.object(stage_worker, 'main', inspect):
        yield
