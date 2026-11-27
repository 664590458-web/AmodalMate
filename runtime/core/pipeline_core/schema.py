ROLES = ('mm', 'trellis', 'assembly', 'global')
STAGES = ('mm', 'trellis', 'cleanup', 'scale', 'solid', 'candidates', 'repair', 'assembly')
OWNERS = dict(zip(STAGES, ('mm', 'trellis', 'trellis', 'trellis', 'trellis', 'assembly', 'assembly', 'assembly')))
RUBRICS = dict(mm=['body_consistency', 'target_intent'], trellis=['body_consistency', 'target_intent'],
    cleanup=['preservation'], scale=['correspondence'], solid=['material_structure'],
    candidates=['target_identity'], repair=['edit_fidelity'], assembly=['target_fit'])
