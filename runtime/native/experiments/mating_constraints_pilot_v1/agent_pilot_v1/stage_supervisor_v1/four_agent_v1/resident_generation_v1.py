import argparse
import gc
import json
import os
from pathlib import Path
import random
import socket
import sys
import time
import traceback

from common import HERE, PROJECT, SUP, digest, load, read, save
from resident_protocol_v1 import POLICY, receive
import gpu_residency_v1 as residency


LIBRARY = PROJECT / 'experiments/interface_batch_v2/scripts'


def validate_job(job, checksum, role, batch, endpoint):
    job = Path(job)
    if job.is_symlink() or job.resolve() != job or job.name != 'worker_job.json':
        raise ValueError('Only a canonical controller generation job is accepted')
    directory = job.parents[2]
    plan = read(batch / 'plan.json')
    if directory.parent != HERE / 'runs' or directory.name not in {row['run_name'] for row in plan['cases']}:
        raise PermissionError('Run is outside the authorized batch')
    if digest(job) != checksum:
        raise ValueError('Generation job changed')
    settings = read(job)
    if (settings.get('stage') != role or settings.get('operation') != 'default'
            or settings.get('phase') != 'execute' or settings.get('code')):
        raise PermissionError('Resident service accepts only default generation, never agent code')
    root = Path(settings['root'])
    spec = read(directory / 'spec.json')
    expected = job.parent / 'workspace/cases' / spec['case_id']
    if root != expected or root.resolve() != expected or not spec.get('generation_authorized'):
        raise PermissionError('Generation root or authorization mismatch')
    binding = spec.get(POLICY, {})
    if (binding.get('batch') != str(batch) or binding.get('plan_sha256') != digest(batch / 'plan.json')
            or binding.get('endpoints', {}).get(role) != endpoint):
        raise PermissionError('Resident endpoint is not bound to this run')
    state = read(directory / 'state.json')
    attempt = next((row for row in state['attempts'] if row['id'] == job.parent.name), None)
    if state['status'] != 'active' or not attempt or attempt['stage'] != role or attempt['status'] not in ('reserved', 'running'):
        raise ValueError('Attempt is not an active fresh generation')
    for filename, expected_hash in read(directory / 'release.json')['files'].items():
        if digest(filename) != expected_hash:
            raise ValueError('Frozen runtime changed: ' + filename)
    if (root / 'worker_result.json').exists() or (root / 'outputs' / ('mm' if role == 'mm' else 'G4')).exists():
        raise ValueError('Never replay a completed or partial generation')
    return settings, root


class GenerationEngine:
    def __init__(self, role, directory, device_residency=residency.CPU_OFFLOAD):
        residency.loading_options(device_residency)
        self.paths = load('worker_paths', LIBRARY / 'worker_paths.py')
        self.denied = self.paths.private_roots()
        self.device_residency = device_residency
        self.role, self.directory, self.current_root = role, directory, None
        self.pipeline = None
        self.loads = 0
        self.jobs = 0
        self.cached_models = {}
        self.feature_extractor = None

    def audit(self, event, arguments):
        if event != 'open' or not arguments or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).resolve()
        blocked_parts = {'scoring_only', 'selection_private', 'screening_only', 'selection', 'delivery', 'review'}
        if (blocked_parts.intersection(path.parts) or path.name.startswith('B_')
                or self.paths.private_file(path, self.denied)):
            raise PermissionError('GT, B, selection and credentials are forbidden to generation')
        flags = arguments[2] if len(arguments) > 2 else 0
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            if self.paths.outside_workspace(path, self.directory, self.current_root):
                raise PermissionError('Generation writes outside its workspace/cache')
        if path.is_relative_to(HERE / 'runs') and not (self.current_root is not None and path.is_relative_to(self.current_root)):
            raise PermissionError('No reading other runs or role workspaces')

    def configure_cache(self):
        for key, name in dict(HF_HOME='hf', TORCH_HOME='torch', TORCH_EXTENSIONS_DIR='torch_extensions',
                TRITON_CACHE_DIR='triton', NUMBA_CACHE_DIR='numba', XDG_CACHE_HOME='xdg', MPLCONFIGDIR='matplotlib',
                TMPDIR='tmp', CUDA_CACHE_PATH='cuda').items():
            path = self.directory / 'cache' / name
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)
        os.environ['FLEX_GEMM_AUTOTUNE_CACHE_PATH'] = str(self.directory / 'cache/flex_gemm_autotune.json')

    def warmup(self):
        self.configure_cache()
        sys.path[:0] = [str(PROJECT / 'vendor/python'), str(PROJECT / 'vendor/mm'),
            str(PROJECT / 'vendor/trellis2'), str(LIBRARY), str(SUP)]
        import torch
        options = residency.loading_options(self.device_residency)
        if self.role == 'mm':
            os.environ.update(FLUX_MODEL_PATH=os.environ['FLUX_MODEL_PATH'],
                FLUX_CONTROLNET_PATH=os.environ['FLUX_CONTROLNET_PATH'],
                FLUX_DEVICE='cuda:0', FLUX_CPU_OFFLOAD='1' if options['cpu_offload'] else '0')
            import api_server_flux_inpainting as server
            self.pipeline = server._load_pipeline_if_needed()
        else:
            os.environ.update(ATTN_BACKEND='flash_attn', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
            from trellis2 import models
            import trellis2.pipelines.trellis2_image_to_3d as pipeline_module
            import trellis2.modules.image_feature_extractor as features
            from trellis2.pipelines import samplers
            weights = Path(os.environ['AMODAL_MATE_TRELLIS_DIR'])
            configuration = read(weights / 'official_pipeline.json')['args']
            mapping = dict(sparse_structure_decoder='trellis1/ckpts/ss_dec_conv3d_16l8_fp16',
                sparse_structure_flow_model='trellis2/ckpts/ss_flow_img_dit_1_3B_64_bf16',
                shape_slat_decoder='trellis2/ckpts/shape_dec_next_dc_f16c32_fp16',
                shape_slat_flow_model_512='trellis2/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16',
                shape_slat_flow_model_1024='trellis2/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16')
            self.cached_models = {str(weights / relative): models.from_pretrained(str(weights / relative)) for relative in mapping.values()}
            loaded = {name: self.cached_models[str(weights / relative)] for name, relative in mapping.items()}
            feature_path = os.environ['AMODAL_MATE_DINO_DIR']
            self.feature_extractor = features.DinoV3FeatureExtractor(feature_path)
            self.pipeline = pipeline_module.Trellis2ImageTo3DPipeline(models=loaded,
                sparse_structure_sampler=getattr(samplers, configuration['sparse_structure_sampler']['name'])(**configuration['sparse_structure_sampler']['args']),
                shape_slat_sampler=getattr(samplers, configuration['shape_slat_sampler']['name'])(**configuration['shape_slat_sampler']['args']),
                sparse_structure_sampler_params=configuration['sparse_structure_sampler']['params'],
                shape_slat_sampler_params=configuration['shape_slat_sampler']['params'],
                shape_slat_normalization=configuration['shape_slat_normalization'],
                image_cond_model=self.feature_extractor, rembg_model=None, low_vram=options['low_vram'])
            self.pipeline.cuda()
            models.from_pretrained = lambda path: self.cached_models[path]
            features.DinoV3FeatureExtractor = lambda path: self.feature_extractor if path == feature_path else None
            pipeline_module.Trellis2ImageTo3DPipeline = lambda **kwargs: self.pipeline
        self.residency_status()
        self.loads += 1

    def residency_status(self):
        import torch
        return residency.memory_status(self, torch)

    def generate(self, settings, root):
        import numpy as np
        import torch
        previous_common = sys.modules.get('common')
        self.current_root = root
        try:
            os.environ['INTERFACE_CASE_ROOT'] = str(root)
            load('common', LIBRARY / 'common.py')
            self.configure_cache()
            sys.modules.pop('roi_tracking', None)
            seed = settings.get('global_generation_seed')
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
            if self.role == 'mm':
                from mm_prompting import require_prompt
                require_prompt(settings.get('parameters') or {})
            generation = load('resident_original_generation', SUP / 'generation.py')
            started = time.monotonic()
            with residency.allocator_scope(self.device_residency, torch):
                getattr(generation, self.role)(root, settings['parameters'])
            memory = self.residency_status()
            self.jobs += 1
            result = dict(completed=True, result={}, resident=dict(model_loads=self.loads, generation_number=self.jobs,
                seconds=time.monotonic() - started, output_reused=False,
                independent_inspection_pending=True, gpu_memory=memory))
            save(root / 'worker_result.json', result)
            return result
        except Exception as error:
            result = dict(completed=False, error_type=type(error).__name__, reason=str(error)[:2000])
            save(root / 'worker_result.json', result)
            save(root / 'failure.json', result)
            raise
        finally:
            sys.modules['common'] = previous_common
            sys.modules.pop('roi_tracking', None)
            self.current_root = None
            gc.collect()
            residency.release_unused(self.device_residency, torch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=['mm', 'trellis'], required=True)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--parent-pid', type=int, required=True)
    args = parser.parse_args()
    import ctypes
    import signal
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM) != 0 or os.getppid() != args.parent_pid:
        raise RuntimeError('Resident service must remain owned by its live batch supervisor')
    batch = args.batch.resolve()
    directory = batch / 'services' / args.role
    directory.mkdir(parents=True, exist_ok=True)
    engine = GenerationEngine(args.role, directory)
    save(directory / 'status.json', dict(status='loading', pid=os.getpid(), role=args.role))
    engine.warmup()
    active = [False]

    def audit(event, arguments):
        if active[0]:
            engine.audit(event, arguments)

    sys.addaudithook(audit)
    seen = set()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(args.endpoint)
        os.chmod(args.endpoint, 0o600)
        listener.listen(1)
        save(directory / 'status.json', dict(status='ready', pid=os.getpid(), role=args.role,
            model_loads=engine.loads, original_offload_policy=True, checkpoint_or_precision_changed=False))
        while True:
            connection, _ = listener.accept()
            failed = False
            with connection:
                try:
                    connection.settimeout(30)
                    payload = receive(connection)
                    if payload.get('operation') == 'health':
                        result = dict(status='ready', jobs=engine.jobs, model_loads=engine.loads)
                    elif payload.get('operation') == 'generate':
                        settings, root = validate_job(payload['job'], payload['sha256'], args.role, batch, args.endpoint)
                        if payload['job'] in seen:
                            raise ValueError('Duplicate request; generation is never automatically replayed')
                        seen.add(payload['job'])
                        active[0] = True
                        try:
                            result = engine.generate(settings, root)
                        except Exception:
                            failed = True
                            raise
                        finally:
                            active[0] = False
                    else:
                        raise ValueError('Unknown resident operation')
                except Exception as error:
                    traceback.print_exc()
                    result = dict(completed=False, error_type=type(error).__name__, reason=str(error)[:2000])
                connection.sendall(json.dumps(result).encode() + b'\n')
            if failed:
                save(directory / 'status.json', dict(status='failed', reason=result, generation_not_replayed=True))
                raise SystemExit(1)


if __name__ == '__main__':
    main()
