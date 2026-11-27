from types import SimpleNamespace
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy
import gpu_residency_v1 as residency


class ResidencyTests(unittest.TestCase):
    def torch(self):
        return SimpleNamespace(cuda=SimpleNamespace(empty_cache=Mock(),
            memory_allocated=lambda: 1024**2, memory_reserved=lambda: 2 * 1024**2,
            max_memory_allocated=lambda: 3 * 1024**2))

    def parameter(self, device='cuda'):
        return SimpleNamespace(device=SimpleNamespace(type=device), numel=lambda: 100, element_size=lambda: 2)

    def module(self, *parameters):
        return SimpleNamespace(parameters=lambda: iter(parameters))

    def engine(self, *modules, mode=residency.GPU_WEIGHTS):
        return SimpleNamespace(role='mm', device_residency=mode,
            pipeline=SimpleNamespace(components=dict(enumerate(modules))))

    def test_gpu_loading_disables_offload_and_low_vram(self):
        self.assertEqual(residency.loading_options(residency.GPU_WEIGHTS),
            dict(cpu_offload=False, low_vram=False))

    def test_legacy_loading_remains_explicit(self):
        self.assertEqual(residency.loading_options(residency.CPU_OFFLOAD),
            dict(cpu_offload=True, low_vram=True))

    def test_unknown_loading_mode_rejected(self):
        with self.assertRaises(ValueError):
            residency.loading_options('automatic_fallback')

    def test_gpu_cache_retained_and_function_restored(self):
        torch = self.torch()
        original = torch.cuda.empty_cache
        with residency.allocator_scope(residency.GPU_WEIGHTS, torch):
            torch.cuda.empty_cache()
        residency.release_unused(residency.GPU_WEIGHTS, torch)
        original.assert_not_called()
        self.assertIs(torch.cuda.empty_cache, original)

    def test_cache_scope_restores_after_failure(self):
        torch = self.torch()
        original = torch.cuda.empty_cache
        with self.assertRaises(RuntimeError):
            with residency.allocator_scope(residency.GPU_WEIGHTS, torch):
                raise RuntimeError('Synthetic generation error')
        self.assertIs(torch.cuda.empty_cache, original)

    def test_legacy_cache_release_retained(self):
        torch = self.torch()
        with residency.allocator_scope(residency.CPU_OFFLOAD, torch):
            torch.cuda.empty_cache()
        residency.release_unused(residency.CPU_OFFLOAD, torch)
        self.assertEqual(torch.cuda.empty_cache.call_count, 2)

    def test_memory_reports_real_weights_not_exclusivity(self):
        parameter = self.parameter()
        engine = self.engine(self.module(parameter), self.module(parameter), None)
        status = residency.memory_status(engine, self.torch())
        self.assertEqual(status['parameter_bytes_by_device'], dict(cuda=200))
        self.assertEqual(status['reserved_mib'], 2)
        self.assertFalse(status['exclusive_gpu'])
        self.assertFalse(status['artificial_reservation'])

    def test_cpu_weights_rejected_in_gpu_mode(self):
        with self.assertRaisesRegex(RuntimeError, 'no silent CPU offload'):
            residency.memory_status(self.engine(self.module(self.parameter('cpu'))), self.torch())

    def test_missing_weights_rejected_in_gpu_mode(self):
        with self.assertRaises(RuntimeError):
            residency.memory_status(self.engine(None), self.torch())

    def test_trellis_includes_image_encoder(self):
        engine = SimpleNamespace(role='trellis', device_residency=residency.GPU_WEIGHTS,
            pipeline=SimpleNamespace(models={'shape': self.module(self.parameter())}),
            feature_extractor=SimpleNamespace(model=self.module(self.parameter('cpu'))))
        with self.assertRaises(RuntimeError):
            residency.memory_status(engine, self.torch())

    def test_shared_pool_selects_gpu_weights(self):
        import resident_pool_v1 as pool
        binding = pool.binding()
        self.assertEqual(binding['device_residency'], residency.GPU_WEIGHTS)
        self.assertTrue(binding['retain_allocator_cache'])
        self.assertFalse(binding['exclusive_gpu'])

    def test_mm_warmup_uses_full_cuda_path(self):
        import resident_generation_v1 as generation
        torch = self.torch()
        pipeline = SimpleNamespace(components={'transformer': self.module(self.parameter())})
        server = SimpleNamespace(_load_pipeline_if_needed=Mock(return_value=pipeline))
        engine = generation.GenerationEngine('mm', Path('/unused'), residency.GPU_WEIGHTS)
        with patch.dict(sys.modules, {'torch': torch, 'api_server_flux_inpainting': server}), \
                patch.object(engine, 'configure_cache'), patch.object(sys, 'path', list(sys.path)), \
                patch.dict(os.environ):
            engine.warmup()
            self.assertEqual(os.environ['FLUX_CPU_OFFLOAD'], '0')
            self.assertIs(engine.pipeline, pipeline)
            self.assertEqual(engine.loads, 1)
            server._load_pipeline_if_needed.assert_called_once_with()

    def test_generation_retains_weights_and_allocator(self):
        import resident_generation_v1 as generation
        torch = self.torch()
        original = torch.cuda.empty_cache
        engine = generation.GenerationEngine('mm', Path('/unused'), residency.GPU_WEIGHTS)
        engine.pipeline = SimpleNamespace(components={'transformer': self.module(self.parameter())})
        engine.loads = 1
        implementation = SimpleNamespace(mm=Mock(side_effect=lambda root, parameters: torch.cuda.empty_cache()))
        with tempfile.TemporaryDirectory(dir=generation.HERE / 'cache') as temporary, \
                patch.dict(sys.modules, {'torch': torch, 'mm_prompting': SimpleNamespace(require_prompt=Mock())}), \
                patch.object(engine, 'configure_cache'), patch.object(generation, 'load', return_value=implementation), \
                patch.dict(os.environ):
            result = engine.generate({'parameters': {'prompt': 'Synthetic CPU test'}}, Path(temporary))
        self.assertTrue(result['completed'])
        self.assertEqual(result['resident']['model_loads'], 1)
        self.assertEqual(result['resident']['gpu_memory']['parameter_bytes_by_device'], dict(cuda=200))
        self.assertFalse(result['resident']['output_reused'])
        original.assert_not_called()
        self.assertIs(torch.cuda.empty_cache, original)

    def test_long_slices_do_not_change_total_budget(self):
        import workflow_policy_v1 as policy
        self.assertEqual(policy.settings()['first_slice_seconds'], 10800)
        self.assertEqual(policy.settings()['recovery_slice_seconds'], 10800)
        self.assertNotIn('resource_limits', policy.settings())
        self.assertEqual(policy.settings({'first_slice_seconds': 1800})['first_slice_seconds'], 1800)


if __name__ == '__main__':
    unittest.main()
