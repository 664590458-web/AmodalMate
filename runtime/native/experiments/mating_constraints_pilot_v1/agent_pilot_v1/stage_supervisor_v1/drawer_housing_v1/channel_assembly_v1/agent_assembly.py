import argparse
import base64
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SUPERVISOR = HERE.parents[1]
sys.path.insert(0, str(SUPERVISOR))
sys.path.insert(0, str(SUPERVISOR / 'progress_control_v3'))
from transport import Transport
from paths import CPU, digest, read, save


def tool(name, description, properties):
    return dict(type='function', name=name, description=description, strict=True,
        parameters=dict(type='object', properties=properties, required=list(properties), additionalProperties=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['search', 'select', 'review'])
    mode = parser.parse_args().mode
    directory = HERE / 'agent_run'
    directory.mkdir(exist_ok=True)
    journal = directory / (mode + '_transaction.json')
    if journal.exists():
        raise ValueError('Existing transaction must be reconciled, not replayed')
    snapshot = {name: read(HERE / (name + '.json')) for name in ['protocol', 'A_candidate_frozen', 'B_input_audit', 'upstream_acceptance']}
    if mode == 'search':
        snapshot['known_methods'] = [
            dict(id='complete_B_static_rigid_search', applicable=True,
                adaptation='Four supported walls/two openings, not old five-wall blind-pocket constraint'),
            dict(id='largest_component_removal', applicable=False,
                reason='Known thin sheet was larger than housing; already removed with exact retained-face proof; do not repeat'),
            dict(id='local_bore_regularization', applicable=False, reason='Rectangular channel is not a circular bore')]
        snapshot['tests'] = '8 local synthetic checks passed: clear containment, disjoint rejection, shallow rejection, colliding head, outside head, slab clipping, rigid rotations, missing support.'
        tools = [tool('run_channel_search', 'Run the frozen first static search without edits, scaling or GT. Reject only with a concrete unmet prerequisite.',
            dict(proceed={'type': 'boolean'}, reason={'type': 'string'}, known_method_adaptation={'type': 'string'}, limitations={'type': 'string'}))]
    elif mode == 'select':
        snapshot['search_result'] = read(HERE / 'search_v1/summary.json')
        snapshot['multiple_solutions'] = read(HERE / 'search_v1/search.json')['successes']
        snapshot['selection_diagnostic'] = ('The first ranking maximized axial overlap, which preferred a loose transverse fit '
            '(31.722 mm each side) over the alternative with 1.722 mm each side; all satisfy collision and engagement. '
            'Decide which already-tested orientation family best matches rectangular guided containment using complete B. '
            'Do not claim permanent contact, uniqueness, GT truth or modify acceptance thresholds. Preserve symmetric alternatives. '
            'This is evidence-based selection of existing poses, not another geometry repair or search.')
        tools = [tool('select_static_candidates', 'Choose from exactly evaluated static poses using B fit evidence, preserve remaining symmetric alternatives and prior loose solutions.',
            dict(selected_orientation={'type': 'integer'}, equivalent_orientations={'type': 'array', 'items': {'type': 'integer'}},
                reason={'type': 'string'}, limitations={'type': 'string'}))]
    else:
        snapshot['search_result'] = read(HERE / 'selection_v2/summary.json')
        snapshot['multiple_solutions'] = read(HERE / 'selection_v2/preserved_solutions.json')
        tools = [tool('review_static_assembly', 'Review actual assembly evidence. Static containment does not certify true recovery, snug contact, locking or insertion path.',
            dict(static_containment_accepted={'type': 'boolean'}, reason={'type': 'string'},
                unresolved_limits={'type': 'string'}, reusable_lesson={'type': 'string'}))]
    content = [dict(type='input_text', text=json.dumps(snapshot, ensure_ascii=False))]
    image = HERE / ('selection_v2' if mode == 'review' else 'search_v1') / 'key_assembly_views.jpg'
    if mode in ('select', 'review') and image.exists():
        content.append(dict(type='input_image', detail='high', image_url='data:image/jpeg;base64,' + base64.b64encode(image.read_bytes()).decode()))
    messages = [dict(role='system', content='You supervise this authorized development assembly experiment. '
        'Retrieve and reuse applicable known methods; do not force a blind pocket or circular-hole tool onto a two-ended rectangular channel. '
        'The main session has implemented the adapter: do not claim you invented or implemented it autonomously. '
        'B is fixed and immutable, A scale and candidate were frozen before B, GT unavailable. '
        'Make one explicit tool decision from supplied evidence. Do not approve unrun checks or confuse static feasibility with true shape recovery. '
        'The current task is to finish assembly, not stop at upstream mesh acceptance.'), dict(role='user', content=content)]
    save(journal, dict(status='requesting', mode=mode, inputs_sha256={str(HERE / (name + '.json')): digest(HERE / (name + '.json'))
        for name in ['protocol', 'A_candidate_frozen', 'B_input_audit']}))
    transport = Transport(directory, None, None, soft_limits=dict(model_requests=32, known_tokens=200000))
    response = transport.request(messages, tools)
    calls = [row for row in response['output'] if row.get('type') == 'function_call']
    if len(calls) != 1 or calls[0]['name'] != tools[0]['name']:
        save(journal, dict(status='no_executable_decision', response_index=len(transport.calls)), replace=True)
        raise ValueError('External model did not issue the required decision')
    decision = json.loads(calls[0]['arguments'])
    save(directory / (mode + '_decision.json'), decision)
    if mode == 'search' and decision['proceed']:
        save(journal, dict(status='worker_started', decision=decision), replace=True)
        with (HERE / 'search.log').open('w') as stream:
            process = subprocess.run([CPU, '-B', str(HERE / 'run_search.py')],
                cwd=HERE, stdout=stream, stderr=subprocess.STDOUT)
        save(journal, dict(status='worker_completed' if process.returncode == 0 else 'worker_failed',
            returncode=process.returncode, decision=decision), replace=True)
    else:
        save(journal, dict(status='decision_completed', decision=decision), replace=True)
    print(json.dumps(decision, ensure_ascii=False))


if __name__ == '__main__':
    main()
