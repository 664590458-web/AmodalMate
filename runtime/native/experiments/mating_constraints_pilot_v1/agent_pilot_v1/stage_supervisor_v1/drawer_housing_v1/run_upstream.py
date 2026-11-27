import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V3 = ROOT / 'progress_control_v3'
sys.path[:0] = [str(V3), str(ROOT)]

from contracts import default_contract
from gate import RepairSupervisor, contract_v2
from paths import digest, manifest, read, save, verify
from policy import progress_contract
from runtime import GateBackend, GateController, GateMemory, install_tools


class HousingMemory(GateMemory):
    def initialize(self):
        records = super().initialize()
        if not any(record['id'] == 'preserve_observed_housing_cavity' for record in records):
            records.append(dict(id='preserve_observed_housing_cavity', stages=['mm', 'trellis', 'cleanup', 'solid'],
                tags=['missing_target', 'internal_shell', 'multilayer', 'wrong_body', 'unresolved_material_structure'],
                operation=None, maturity='task_constraint_not_validated_repair',
                conditions='Visible rectangular housing entrance and intentional interior cavity.',
                exclusions='Never use solid-block cavity filling; never infer duplicates from component count alone.',
                reminder='Preserve roof, floor, side walls, entrance and real interior. Known 004 double-shell selection needs its specific evidence. '
                         'Known 003 collinear-face/precision correction may address actual numerical defects but cannot prove a cavity exists.'))
            save(self.directory / 'catalog.json', dict(methods=records), replace=True)
        return records

    def lookup(self, stage, issues):
        excluded = {'bore_regularization_v1', 'precision_export_v1', 'scaled_bore_precision_v1',
                    'missing_bore_centerline_v1', 'existing_bore_localization_v1', 'mm_through_hole_prompt_is_not_proof'}
        return [record for record in super().lookup(stage, issues) if record['id'] not in excluded]


class HousingController(GateController):
    def snapshot(self):
        messages = super().snapshot()
        messages[0]['content'] += ('\nThis is the UPSTREAM phase of user-approved housing_001: pipeline A is the orange outer '
            'housing (formerly B), pipeline B is the complete blue inner drawer (formerly A). B is unavailable in this phase. '
            'The target is a rectangular entrance into a real hollow housing, NOT a round bore, NOT a solid block. '
            'Reject entrance caps, filled cavities, distorted roof/floor, or inserted extra objects. '
            'Preserve the intentionally real cavity; do not blindly reuse solid-block internal-cavity filling. '
            'Inspect MM before TRELLIS; reject wrong geometry upstream, not downstream drilling. '
            'Mesh topology defects alone may enter the existing diagnosed cleanup corridor. '
            'Known applicable methods first; new targeted diagnosis/repair only with evidence and independently checked results. '
            'This phase ends after reviewed solid output, NOT assembly success. Later rectangular containment needs separate '
            'trusted geometric validation; no bore/planar adapter substitution. Never stop just because a soft token warning fired.')
        return messages


def initialize():
    source = HERE / 'cases/housing_001/inputs'
    contract = default_contract((source / 'prompt.txt').read_text().strip())
    contract = progress_contract(contract_v2(contract))
    contract['stages'] = contract['stages'][:5]
    contract.update(attachment_type='rectangular_containment', phase='upstream_only_not_assembly',
        whole_task_success=False, selection_bias='User-approved development example, not blind/random evaluation')
    for stage in contract['stages']:
        if stage['id'] == 'mm':
            stage['rubrics']['target_intent'] = 'The front rectangular opening and hollow-housing cues continue across the occluded region; no cap, added drawer or extra parts.'
        elif stage['id'] == 'solid':
            stage['rubrics']['material_structure'] = 'An actual hollow housing with open entrance is retained; a closed surface alone is insufficient. No filling the true cavity.'
    memory = HousingMemory(HERE / 'memory/upstream_v1', 'rectangular_containment')
    memory.initialize()
    engine = RepairSupervisor.create(HERE / 'runs/upstream_v1', contract, memory)
    for group in ('input_A', 'input_B'):
        (engine.directory / group).mkdir()
    for path in source.iterdir():
        shutil.copyfile(path, engine.directory / ('input_B' if path.name.startswith('B_') else 'input_A') / path.name)
    save(engine.directory / 'inputs.json', dict(case_id='housing_001', A=manifest(engine.directory / 'input_A'),
        B=manifest(engine.directory / 'input_B'), GT_copied=False))
    files = {str(path): digest(path) for parent in (ROOT, V3) for path in parent.glob('*.py')}
    files[str(Path(__file__).resolve())] = digest(__file__)
    save(engine.directory / 'release.json', dict(files=files, memory_catalog_sha256=digest(memory.directory / 'catalog.json')))
    return engine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['init', 'status', 'run'])
    parser.add_argument('--gpu', default='3')
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    if arguments.operation == 'init':
        print(initialize().directory)
        return
    directory = HERE / 'runs/upstream_v1'
    memory = HousingMemory(HERE / 'memory/upstream_v1', 'rectangular_containment')
    engine = RepairSupervisor(directory, memory)
    inputs = read(directory / 'inputs.json')
    for side in ('A', 'B'):
        verify(directory / ('input_' + side), inputs[side])
    release = read(directory / 'release.json')
    if any(digest(path) != checksum for path, checksum in release['files'].items()):
        raise ValueError('Frozen implementation changed')
    if digest(memory.directory / 'catalog.json') != release['memory_catalog_sha256']:
        raise ValueError('Frozen method catalog changed')
    install_tools()
    controller = HousingController(engine, GateBackend(engine, arguments.gpu, arguments.send))
    if arguments.operation == 'status' or not arguments.send:
        print(controller.snapshot()[1]['content'][0]['text'])
        return
    with (directory / 'runner.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = controller.live(arguments.resume)
        print(json.dumps(dict(phase_status=result['status'], assembly_success=False)))


if __name__ == '__main__':
    main()
