ASSEMBLY_STAGES = ('candidates', 'repair', 'assembly')


def b_available(state, role):
    solid = state.latest('solid')
    if not (role == 'assembly' and solid and solid['status'] == 'accepted'
            and state.data['handoffs'].get('trellis')):
        return False
    stage = state.next_stage()
    if stage in ASSEMBLY_STAGES:
        return True
    if stage is not None or state.data.get('status') != 'active':
        return False
    assembly = state.latest('assembly')
    if (not assembly or assembly.get('status') != 'accepted'
            or not assembly.get('receipt', {}).get('hard_pass') or not assembly.get('artifact_hash')):
        return False
    pending = state.data.get('pending') or {}
    if pending.get('kind') == 'handoff':
        return bool(pending.get('stage') == 'assembly' and pending.get('owner') == 'assembly'
            and pending.get('attempt') == assembly['id'])
    return bool(pending.get('kind') == 'escalation' and pending.get('source_role') == 'assembly'
        and pending.get('from_stage') == 'assembly' and not state.data['handoffs'].get('assembly'))
