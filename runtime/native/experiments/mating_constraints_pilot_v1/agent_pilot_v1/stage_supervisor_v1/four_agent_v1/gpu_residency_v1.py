from contextlib import contextmanager
from unittest.mock import patch


GPU_WEIGHTS = 'gpu_weights'
CPU_OFFLOAD = 'cpu_offload'


def loading_options(mode):
    if mode not in (GPU_WEIGHTS, CPU_OFFLOAD):
        raise ValueError('Unknown model residency mode')
    return dict(cpu_offload=mode == CPU_OFFLOAD, low_vram=mode == CPU_OFFLOAD)


@contextmanager
def allocator_scope(mode, torch):
    loading_options(mode)
    if mode == GPU_WEIGHTS:
        with patch.object(torch.cuda, 'empty_cache', return_value=None):
            yield
    else:
        yield


def release_unused(mode, torch):
    if loading_options(mode)['cpu_offload']:
        torch.cuda.empty_cache()


def memory_status(engine, torch):
    mode = engine.device_residency
    loading_options(mode)
    if engine.role == 'mm':
        modules = list(engine.pipeline.components.values())
    else:
        modules = list(engine.pipeline.models.values())
        if engine.feature_extractor is not None:
            modules.append(engine.feature_extractor.model)
    seen, device_bytes = set(), {}
    for module in modules:
        if not hasattr(module, 'parameters'):
            continue
        for parameter in module.parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            device = parameter.device.type
            device_bytes[device] = device_bytes.get(device, 0) + parameter.numel() * parameter.element_size()
    if mode == GPU_WEIGHTS and (not device_bytes.get('cuda') or set(device_bytes) != {'cuda'}):
        raise RuntimeError('GPU residency requires all generation parameters on CUDA; no silent CPU offload')
    return dict(mode=mode, parameter_bytes_by_device=device_bytes,
        allocated_mib=round(torch.cuda.memory_allocated() / 1024**2, 1),
        reserved_mib=round(torch.cuda.memory_reserved() / 1024**2, 1),
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        retain_allocator_cache=mode == GPU_WEIGHTS, exclusive_gpu=False, artificial_reservation=False)
