import argparse
import base64
import json
import os
import signal
import subprocess
import sys

from common import AGENT, CASES, CPU, ROOT, digest, env, read, save
from registry import entries, record
from sandbox import execute

sys.path.insert(0, str(AGENT))
from checkpoint_runner import CheckpointRunner, exclusive_run
from codex_transport import CodexRuntime
from toolbox import METHODS, schema

TOOLS = [
    schema('retrieve_methods', 'Retrieve known/persisted methods with applicability and maturity. Provisional methods are not accepted.', {}),
    schema('run_mesh_python', 'Execute your Python geometry diagnostic/repair in numerical sandbox. Imports numpy/scipy/trimesh/manifold3d/PIL. /input is A-only read-only; /work is output. Input NPZ is native units: multiply by evidence.source_to_mm. repaired.npz must use mm. Write result.json with proposal_id/method_id/rationale OR status=abstain/reason. Trusted validation follows. No B/GT/network/credentials/helper source. Max3 scripts,360s each.', {
        'code': {'type': 'string'}, 'method_id': {'type': 'string'}, 'rationale': {'type': 'string'},
        'conditions': {'type': 'string'}, 'contraindications': {'type': 'string'}}),
    schema('construct_and_search', 'After trusted A support passes only: B-sized bore editing and unchanged static search (max312 poses), GLB reload; no GT.', {'attempt': {'type': 'integer'}}),
    schema('reuse_method', 'Execute an already promoted method by exact id. Same sandbox/budget/validation as new code; provisional scripts cannot be auto-reused.', {'method_id': {'type': 'string'}}),
]
INSTRUCTIONS = '''You control a NEW exploratory repair version for a failed A mesh. Actually diagnose stages and attempt a justified new repair, not just recommend scripts. Use run_mesh_python to write and execute your own code. Retrieve known/persisted methods first. Do not call a multi-layer mesh a duplicate shell without evidence. Compare decoded/native/standard/solid. Frozen A-only candidate proposals are hypotheses, NOT truth. Full B and GT are unavailable during repair. Inputs: decoded.npz/native.npz/standard.npz/solid.npz, evidence.json, observation.json, calibration.json, mask.png, A_occluded.png, MM.png.
Repair is bounded to one proposal's support_radius_proposed_mm and allowed_segment_mm; center/axis/scale are immutable. Local material changes must pass trusted manifold difference <=1e-6 mm3 outside that cylinder, unchanged global bounds, finite closed positive solid, exact single-wall support65 rays, and target ROI. These gates cannot be overridden in result.json. Do not silently fill a true cavity: inspect earlier-stage evidence. If evidence cannot disambiguate, save an abstention with concrete findings. No whole-body convex hull, global filling, arbitrary largest-component deletion, or scaling. Local exploratory repair cannot establish true cavity semantics. Output /work/repaired.npz has vertices(float64 mm),faces(int); /work/result.json identifies proposal_id/method_id/rationale. For diagnostics use result.json status=abstain/reason and print compact findings. A thin crack with raw-stage evidence may be locally repaired; don't treat every missing hole as fatal.
After a validated repair call construct_and_search; don't stop at proposal if it can execute. Only trusted positive/cavity/bore/ROI controls and old003/004 regressions can promote a method. Failures are saved, not auto-reusable. Budget6 requests,3 scripts,1 assembly per accepted attempt; no MM/TRELLIS. 65k known-token pre-request ceiling (last response may cross it), max2048 output tokens/request. Finish briefly in Chinese with actual outcomes. Visible protection deferred, not passed; no true recovery claim.
'''


class RepairRuntime(CodexRuntime):
    def request(self, items, tools=None, forced_tool=None, max_output_tokens=2048):
        return super().request(items, tools, forced_tool, max_output_tokens=2048)


class RepairTools:
    def __init__(self, directory):
        self.directory = directory
        self.calls, self.phase_cache = [], {}
        self.scratch_count = self.proposal_count = 0

    def worker(self, script, arguments, directory, result, timeout):
        with (directory/(script+'.log')).open('x') as stream:
            process = subprocess.Popen([CPU, '-B', str(ROOT/(script+'.py')), *arguments], env=env(), stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return dict(status='worker_timeout', automatic_retry=False)
        if process.returncode or not result.exists():
            return dict(status='worker_failed', returncode=process.returncode,
                        detail=(directory/(script+'.log')).read_text(errors='replace')[-2500:])
        return read(result)

    def execute(self, name, arguments):
        if name == 'retrieve_methods':
            return dict(known=METHODS, persisted=entries())
        if name == 'reuse_method':
            method = next((row for row in entries() if row['method_id'] == arguments['method_id'] and row['automatic_reuse_allowed']), None)
            if method is None:
                raise ValueError('No promoted method matches')
            code = ROOT/'methods'/(method['method_id']+'_'+method['code_sha256'][:12])/'program.py'
            if digest(code) != method['code_sha256']:
                raise ValueError('Promoted method hash changed')
            return self.execute('run_mesh_python', dict(code=code.read_text(), **{key:method[key] for key in
                                ('method_id','rationale','conditions','contraindications')}))
        if name == 'run_mesh_python':
            attempts = list((self.directory/'attempts').glob('attempt_*'))
            if len(attempts) >= 3:
                raise ValueError('Three script budget exhausted')
            attempt = self.directory/'attempts'/('attempt_%02d' % len(attempts))
            execution = execute(arguments['code'], self.directory/'input', attempt)
            proposal = {key: arguments[key] for key in ('method_id', 'rationale', 'conditions', 'contraindications')}
            save(attempt/'proposal.json', proposal)
            response = dict(attempt=len(attempts), execution=execution)
            if execution['status'] == 'executed' and (attempt/'work/result.json').is_file():
                checked = self.worker('validate', ['--inputs', str(self.directory/'input'), '--attempt', str(attempt)],
                                      attempt, attempt/'validation.json', 900)
                response['validation'] = {key: value for key, value in checked.items() if key != 'candidate'}
            response['saved_method'] = record(attempt, proposal)
            save(attempt/'tool_result.json', response)
            return response
        if name == 'construct_and_search':
            index = arguments['attempt']
            if type(index) is not int or not 0 <= index < 3:
                raise ValueError('Invalid attempt index')
            attempt = self.directory/'attempts'/('attempt_%02d' % index)
            if (attempt/'assembly').exists() or (attempt/'construct.log').exists():
                raise ValueError('No repeated construction')
            result = self.worker('construct', ['--attempt', str(attempt)], attempt, attempt/'assembly/result.json', 1800)
            if result.get('static_pass'):
                result['method_review'] = self.worker('review', ['--attempt', str(attempt)], attempt, attempt/'controls/report.json', 2400)
            return result
        raise ValueError('Unknown adaptive tool')


def main(case, resume):
    directory = ROOT/'cases'/case
    freeze = read(directory/'input_freeze.json')
    for name, expected in {**freeze['source_files'], **freeze['files']}.items():
        if digest(name) != expected:
            raise ValueError('Frozen inputs changed')
    run = directory/'agent_run'
    if not resume:
        run.mkdir(exist_ok=False)
        image = base64.b64encode((directory/'input/stages.jpg').read_bytes()).decode()
        evidence = read(directory/'input/evidence.json')
        for stage in evidence['stages'].values():
            stage['largest_components'] = stage['largest_components'][:2]
            stage['proposal_rays'] = {name:dict(hit_counts=[len(ray['hits_mm']) for ray in rays], first_ray=rays[0])
                                      for name,rays in stage['proposal_rays'].items()}
        history = [{'role': 'system', 'content': INSTRUCTIONS}, {'role': 'user', 'content': [
            {'type': 'input_text', 'text': json.dumps(evidence, ensure_ascii=False)},
            {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,'+image, 'detail': 'high'}]}]
        save(run/'release.json', dict(files={str(path): digest(path) for path in ROOT.glob('*.py')},
                                      API_requests=6, mesh_scripts=3, MM_runs=0, TRELLIS_runs=0))
    else:
        history = None
        for name, checksum in read(run/'release.json')['files'].items():
            if digest(name) != checksum:
                raise ValueError('Controller release changed; no silent resume')
    with exclusive_run(run):
        runtime = RepairRuntime(run, max_calls=6, read_timeout=180)
        runner = CheckpointRunner(run, runtime, RepairTools(directory), TOOLS, history)
        state = runner.run(resume)
        print(json.dumps(dict(status=state['status'], requests=len(runtime.calls),
                              known_tokens=sum(row.get('usage',{}).get('total_tokens',0) for row in runtime.calls))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.send:
        main(args.case, args.resume)
    else:
        print('Offline: --send enables up to6 requests and3 sandbox scripts per case; no regeneration.')
