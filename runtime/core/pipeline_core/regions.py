import json

import region_evidence_v1
import regions as geometry_regions


def validate(controller, proposal, model_hash, evidence_ids):
    policy = controller.dependencies.actions.repair
    if controller.state.spec.get(policy.POLICY) != policy.policy_binding():
        raise ValueError('Frozen repair tools policy changed')
    if proposal.get('model_hash') != model_hash:
        raise ValueError(json.dumps(dict(code='REGION_EVIDENCE_BINDING',
            rejected=[dict(field='model_hash', reason='obsolete_mesh_or_scale')],
            next_action='Re-measure current mesh/scale; do not reuse old approval.')))
    region_evidence_v1.validate(proposal, controller.state, controller.backend, evidence_ids)
    return geometry_regions.validate_proposal(proposal, model_hash, evidence_ids)
