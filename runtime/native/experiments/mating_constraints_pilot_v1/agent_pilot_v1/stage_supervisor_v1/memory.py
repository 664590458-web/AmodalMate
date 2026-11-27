from pathlib import Path

from paths import AGENT, PROJECT, ROOT, digest, inside, object_hash, read, save, verify


def builtins():
    specifications = [
        ('shell_selection_v1', ['cleanup','solid'], ['duplicate_shell','multilayer','internal_shell'],
         'verified_conditional', 'shell', PROJECT/'methods/shell_selection_v1/select_shell.py',
         'Two independent components; original selector must establish containment, normals and aperture preservation.',
         'Do not remove real cavities or connected layers; >2 components is not the old004 problem.'),
        ('bore_regularization_v1', ['repair'], ['irregular_bore','existing_bore','bore_wall'],
         'verified_conditional', 'bore', PROJECT/'methods/bore_regularization_v1/repair_bore.py',
         'Frozen A-only frame, local support and genuine finite opening; B sizes only after A review.',
         'Not missing-hole localization or global-body repair.'),
        ('precision_export_v1', ['repair'], ['float32_intrusion','export_precision','numerical_collision'],
         'verified_conditional', 'precision', PROJECT/'methods/bore_regularization_v1/repair_bore.py',
         'Known cylindrical Boolean boundary, valid float64 channel, portable export is the defective step.',
         'Never hide genuine blockage or widen tolerances.'),
        ('exact_ray_recheck_v1', ['solid','candidates','repair'], ['ray_miss','support_rejected','missing_wall'],
         'verified_diagnostic', 'exact_rays', PROJECT/'methods/bore_regularization_v1/repair_bore.py',
         'A-only frame and explicit rays; independently recheck a suspected accelerated-ray miss.',
         'A successful diagnostic is not repaired geometry.'),
        ('collinear_face_v1', ['solid','repair'], ['zero_area_face','collinear_face'],
         'verified_conditional', 'collinear', PROJECT/'experiments/mating_constraints_pilot_v1/followup_repair_v2/scripts/collinear_face.py',
         'Exactly collinear zero-area face and unique long-edge neighbor; preserve coordinates and surface.',
         'Not arbitrary remeshing or removal of nondegenerate faces.'),
        ('scaled_bore_precision_v1', ['repair'], ['large_bore','polygon_error','export_precision'],
         'verified_conditional', 'scaled_precision', PROJECT/'experiments/mating_constraints_pilot_v1/followup_repair_v2/scripts/precision_bore.py',
         'Use radius-dependent cutter sections and matching directional quantization; keep the original tolerance.',
         'Not evidence that the interface location or global shape is correct.'),
        ('missing_bore_centerline_v1', ['candidates'], ['missing_bore','no_interface'],
         'exploratory_known', 'localize_missing', AGENT/'unseen_geometry.py',
         'Thin elongated body, target identity and continuous support; retain location ambiguity.',
         'Not arbitrary placement or global distortion; never claim unique recovery.'),
        ('existing_bore_localization_v1', ['candidates'], ['existing_bore','irregular_bore'],
         'verified_conditional', 'localize_existing', AGENT/'unseen_geometry.py',
         'Inspect actual A opening and freeze supported candidates before B.',
         'Do not manufacture a detected opening from a blind recess.'),
    ]
    records = []
    for name, stages, tags, maturity, operation, source, conditions, exclusions in specifications:
        records.append(dict(id=name, stages=stages, tags=tags, maturity=maturity, operation=operation,
                            code_path=str(source), code_sha256=digest(source), conditions=conditions, exclusions=exclusions))
    return records


def historical():
    records = [
        dict(id='mm_through_hole_prompt_is_not_proof',stages=['mm'],tags=['blind_recess','missing_bore','target_intent'],
            maturity='known_failure_lesson',operation=None,conditions='case085 already explicitly requested a through-hole.',
            exclusions='Do not infer image success from wording or bright pixels.',
            reminder='Inspect the actual target. Reject an apparent blind recess/uncertainty at MM and rework MM before 3D; preserve the failure.'),
        dict(id='global_distortion_requires_upstream_rework',stages=['trellis','cleanup','solid','repair','assembly'],
            tags=['global_distortion','wrong_proportions','shaft_too_short'],maturity='known_failure_lesson',operation=None,
            conditions='Compare earliest decoded geometry and later versions before assigning cause.',
            exclusions='Local drilling is not a fix for globally wrong body shape or wall thickness.',
            reminder='case016 lesson: audit the generating stage; do not repeatedly cut downstream or lengthen B.'),
        dict(id='feasible_is_not_true_recovery',stages=['repair','assembly'],tags=['wrong_target','ambiguous_interface'],
            maturity='known_failure_lesson',operation=None,conditions='Geometric success and interface identity are separate.',
            exclusions='No GT supplied to prediction; deferred visible protection is not passed.',
            reminder='Retain plausible multiple solutions; never force an arbitrary unique hole or call static fit true reconstruction.'),
    ]
    for path in sorted((AGENT/'adaptive_repair_v1/methods').glob('*/record.json')):
        original = read(path)
        records.append(dict(id=original['method_id']+'_'+path.parent.name[-12:],
            stages=['trellis','cleanup','solid'], tags=['multilayer','internal_shell','support_rejected'],
            maturity='negative_or_diagnostic_memory', operation=None, source=str(path),
            conditions=original.get('conditions',''), exclusions=original.get('contraindications',''),
            prior_outcome=original.get('validation_status',original.get('status')),
            reminder='Known investigation already attempted; do not rediscover thin-gap filling as a validated repair.'))
    return records


class Memory:
    def __init__(self, directory=ROOT/'memory'):
        self.directory = directory

    def initialize(self):
        path = self.directory/'catalog.json'
        if not path.exists():
            save(path, dict(methods=builtins()+historical()))
        return read(path)['methods']

    def all(self):
        records = self.initialize()
        for path in sorted((self.directory/'learned').glob('*/record.json')):
            records.append(read(path))
        return records

    def lookup(self, stage, issues):
        selected = []
        entries=self.all()
        recognized=any(set(issues).intersection(entry['tags']) for entry in entries if stage in entry['stages'])
        for entry in entries:
            if stage not in entry['stages']:
                continue
            entry = dict(entry, relevant=not recognized or bool(set(issues).intersection(entry['tags'])))
            outcomes=self.directory/'outcomes'/entry['id']
            entry['recent_outcomes']=[read(path) for path in sorted(outcomes.glob('*.json'))[-5:]]
            selected.append(entry)
        return sorted(selected, key=lambda row:(not row['relevant'], row['id']))

    def require(self, method_id):
        method = next((row for row in self.all() if row['id']==method_id), None)
        if method is None or method['operation'] is None:
            raise ValueError('Method is absent or diagnostic history only')
        if digest(method['code_path']) != method['code_sha256']:
            raise ValueError('Known implementation changed; refuse silent reuse')
        return method

    def remember(self, entry, code, evidence):
        key = object_hash([entry, code, evidence])[:20]
        path = self.directory/'learned'/key
        if not path.exists():
            path.mkdir(parents=True)
            (path/'program.py').write_text(code)
            record = dict(entry, id='learned_'+key, maturity='provisional', operation=None,
                          code_path=str(path/'program.py'), code_sha256=digest(path/'program.py'),
                          evidence=evidence, automatic_reuse=False)
            save(path/'record.json', record)
        return read(path/'record.json')

    def record_outcome(self, method_id, evidence):
        from paths import identifier
        identifier(method_id)
        path=self.directory/'outcomes'/method_id/(object_hash(evidence)+'.json')
        if not path.exists():
            save(path,evidence)

    def promote_completed(self, session):
        session=inside(session)
        state=read(session/'state.json')
        contract=read(session/'contract.json')
        if state['status']!='complete' or object_hash(contract)!=state['contract_hash']:
            raise ValueError('Only a complete unchanged reviewed task can promote experience')
        current=[]
        for stage in state['stages']:
            attempt=next(row for row in state['attempts'] if row['id']==state['current'][stage])
            if attempt['status']!='accepted' or attempt['receipt']['hard_pass'] is not True:
                raise ValueError('Independent numerical acceptance and stage review required')
            verify(session/attempt['id'],attempt['files'])
            current.append(attempt)
        for attempt in current:
            method_id=attempt.get('learned_method_id')
            if not method_id:
                continue
            record=next(row for row in self.all() if row['id']==method_id)
            if digest(record['code_path'])!=record['code_sha256']:
                raise ValueError('Learned code changed')
            record.update(maturity='validated_on_completed_case',operation='learned_script',automatic_reuse=False,
                attachment_type=contract['attachment_type'],validation_session=str(session),
                validation_contract_hash=state['contract_hash'],
                reuse_rule='Retrieve and trial in the same stage/type sandbox; never skip applicability or review. One case is not general validation.')
            save(Path(record['code_path']).parent/'record.json',record,replace=True)
