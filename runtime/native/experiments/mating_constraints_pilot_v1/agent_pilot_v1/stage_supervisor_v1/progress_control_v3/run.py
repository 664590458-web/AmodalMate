import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from contracts import default_contract
from gate import RepairSupervisor, contract_v2
from paths import OLD, ROOT, digest, identifier, load, manifest, read, save, verify
from runtime import DiagnosticBackendMixin, GateBackend, GateController, GateMemory, install_tools
from policy import progress_contract


def initialize(name, case):
    identifier(name)
    planar = case == 'planar_001'
    source = ROOT/'non_bore_pilot_v1/cases/planar_001/inputs' if planar else OLD/'cases'/case/'inputs'
    contract = default_contract((source/'prompt.txt').read_text().strip())
    if planar:
        contract.update(attachment_type='planar_seating', maximum_pose_evaluations_per_candidate=36,
            numerical=dict(contact_gap_mm=.001, collision_volume_mm3=1e-6,
                minimum_contact_coverage=.9, normal_dot_max=-.9999), known_B_contact_face_given=True,
            selection_bias='simple planar development example; not a random test')
    memory = GateMemory(HERE/'memory'/name, contract['attachment_type'])
    memory.initialize()
    engine = RepairSupervisor.create(HERE/'runs'/name, progress_contract(contract_v2(contract)), memory)
    names = ['A_occluded.png', 'A_visible_white.png', 'A_visible_mask.png', 'occluder_mask.png',
             'camera.json', 'observation.json', 'trellis_crop_override.json', 'prompt.txt',
             'B_full.ply', 'B_contact.json' if planar else 'B_fit.json']
    for group in ('input_A', 'input_B'):
        (engine.directory/group).mkdir()
    for filename in names:
        shutil.copyfile(source/filename, engine.directory/('input_B' if filename.startswith('B_') else 'input_A')/filename)
    save(engine.directory/'inputs.json', dict(case_id=case, A=manifest(engine.directory/'input_A'),
        B=manifest(engine.directory/'input_B'), GT_copied=False))
    sources = {str(path): digest(path) for parent in (ROOT, HERE, ROOT/'non_bore_pilot_v1')
               for path in parent.glob('*.py')}
    save(engine.directory/'release.json', dict(files=sources,
        memory_catalog_sha256=digest(memory.directory/'catalog.json')))
    return engine


def backend_type_for(contract):
    if contract['attachment_type'] != 'planar_seating':
        return GateBackend
    previous_paths = list(sys.path)
    try:
        planar = load('v3_planar_adapter', ROOT/'non_bore_pilot_v1/run.py')
    finally:
        sys.path[:] = previous_paths
    return type('PlanarGateBackend', (DiagnosticBackendMixin, planar.PlanarBackend), {})


def main():
    parser = argparse.ArgumentParser(description='Independent progress-first v3; resource warnings, unchanged acceptance, no migration of frozen runs.')
    parser.add_argument('operation', choices=['init', 'status', 'run'])
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--case', choices=['planar_001', 'case_034', 'case_077', 'case_085'], default='planar_001')
    parser.add_argument('--gpu')
    parser.add_argument('--execute-generators', action='store_true')
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    identifier(arguments.run_name)
    if arguments.operation == 'init':
        print(initialize(arguments.run_name, arguments.case).directory)
        return
    directory = HERE/'runs'/arguments.run_name
    contract = read(directory/'contract.json')
    memory = GateMemory(HERE/'memory'/arguments.run_name, contract['attachment_type'])
    engine = RepairSupervisor(directory, memory)
    inputs = read(directory/'inputs.json')
    verify(directory/'input_A', inputs['A'])
    verify(directory/'input_B', inputs['B'])
    release = read(directory/'release.json')
    if any(digest(path) != checksum for path, checksum in release['files'].items()):
        raise ValueError('Frozen implementation changed; do not restart the run')
    if digest(memory.directory/'catalog.json') != release['memory_catalog_sha256']:
        raise ValueError('Frozen method catalog changed')
    backend_type = backend_type_for(contract)
    install_tools()
    backend = backend_type(engine, arguments.gpu, arguments.execute_generators)
    controller = GateController(engine, backend)
    if arguments.operation == 'status' or not arguments.send:
        print(controller.snapshot()[1]['content'][0]['text'])
        return
    with (directory/'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = controller.live(arguments.resume)
        print(json.dumps(dict(status=result['status'], state=str(engine.path))))


if __name__ == '__main__':
    main()
