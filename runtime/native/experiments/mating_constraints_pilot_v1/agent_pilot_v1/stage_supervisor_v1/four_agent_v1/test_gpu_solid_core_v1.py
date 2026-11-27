"""CPU-only mathematical regression tests; no agent or voxelize invocation.

Copy beside gpu_solid_core_v1.py and run with:
  "$AMODAL_MATE_TRELLIS_PYTHON" -B test_gpu_solid_core_v1.py -v

Before integration, explicitly select the frozen source for validation:
  GPU_SOLID_CORE_SOURCE=/absolute/path/to/gpu_voxelize.py <python> -B <test> -v

The default never silently falls back to the experimental source. Missing
dependencies or source files fail rather than skip. CUDA is hidden before torch
is imported; only parity's as_tensor device argument is redirected to CPU.
"""

import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
from scipy import ndimage
import torch


SOURCE = Path(os.environ.get(
    "GPU_SOLID_CORE_SOURCE",
    str(Path(__file__).resolve().with_name("gpu_solid_core_v1.py")),
)).resolve()
SPEC = importlib.util.spec_from_file_location("gpu_solid_core_v1_under_test", SOURCE)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load core source: {SOURCE}")
CORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORE)
torch.set_num_threads(1)


def active_cells_reference(field):
    cell_shape = tuple(max(size - 1, 0) for size in field.shape)
    counts = np.zeros(cell_shape, dtype=np.int64)
    for corner in np.ndindex(2, 2, 2):
        region = tuple(slice(offset, offset + size)
                       for offset, size in zip(corner, cell_shape))
        counts += field[region]
    return int(np.count_nonzero((counts != 0) & (counts != 8)))


class ClosingTests(unittest.TestCase):
    def check_closing(self, field):
        before = field.clone()
        expected = ndimage.binary_closing(
            field.numpy().copy(),
            structure=ndimage.generate_binary_structure(3, 1),
            iterations=1, border_value=0,
        )
        actual = CORE.closing(field)
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.bool)
        self.assertEqual(tuple(actual.shape), tuple(field.shape))
        np.testing.assert_array_equal(actual.numpy(), expected)
        self.assertTrue(torch.equal(field, before), "closing mutated input")
        actual.logical_not_()
        self.assertTrue(torch.equal(field, before), "closing output aliases input")

    def test_random_empty_full_and_singleton_dimensions(self):
        random = np.random.default_rng(20261031)
        for shape in ((1, 1, 1), (1, 5, 7), (5, 1, 7), (5, 7, 1),
                      (2, 2, 2), (3, 4, 5), (9, 10, 11)):
            for density in (0.0, 0.1, 0.5, 0.9, 1.0):
                with self.subTest(shape=shape, density=density):
                    field = torch.from_numpy(random.random(shape) < density)
                    self.check_closing(field)

    def test_zero_boundary_faces(self):
        field = torch.ones((5, 6, 7), dtype=torch.bool, device="cpu")
        expected = np.zeros((5, 6, 7), dtype=bool)
        expected[1:-1, 1:-1, 1:-1] = True
        np.testing.assert_array_equal(CORE.closing(field).numpy(), expected)
        self.check_closing(field)

    def test_six_neighbor_not_full_cube_structure(self):
        field = torch.zeros((7, 7, 7), dtype=torch.bool, device="cpu")
        field[3, 3, 2] = True
        field[3, 3, 4] = True
        expected = ndimage.binary_closing(
            field.numpy(), structure=ndimage.generate_binary_structure(3, 1),
            border_value=0,
        )
        cube = ndimage.binary_closing(
            field.numpy(), structure=np.ones((3, 3, 3), dtype=bool),
            border_value=0,
        )
        self.assertFalse(np.array_equal(expected, cube))
        self.check_closing(field)

    def test_noncontiguous_input(self):
        random = np.random.default_rng(17)
        field = torch.from_numpy(random.random((8, 9, 10)) < 0.4).permute(2, 0, 1)
        self.assertFalse(field.is_contiguous())
        self.check_closing(field)


class ParityTests(unittest.TestCase):
    def check_parity(self, events):
        before = events.copy()
        expected = (np.cumsum(events, axis=1, dtype=np.int64) & 1).astype(np.uint8)
        original_as_tensor = torch.as_tensor

        def cpu_as_tensor(data, *args, **kwargs):
            device = kwargs.get("device")
            if device is not None and torch.device(device).type == "cuda":
                kwargs["device"] = "cpu"
            return original_as_tensor(data, *args, **kwargs)

        with mock.patch.object(CORE.torch, "as_tensor", side_effect=cpu_as_tensor) as patched:
            actual = CORE.parity(events)
        patched.assert_called_once()
        self.assertIs(torch.as_tensor, original_as_tensor)
        self.assertEqual(actual.device.type, "cpu")
        self.assertEqual(actual.dtype, torch.uint8)
        np.testing.assert_array_equal(actual.numpy(), expected)
        np.testing.assert_array_equal(events, before, err_msg="parity mutated input")
        actual.fill_(7)
        np.testing.assert_array_equal(events, before, err_msg="parity output aliases input")

    def test_random_empty_full_and_singleton_dimensions(self):
        random = np.random.default_rng(9159)
        for shape in ((0, 7), (3, 0), (1, 1), (1, 257), (5, 1025)):
            for density in (0.0, 0.3, 1.0):
                with self.subTest(shape=shape, density=density):
                    self.check_parity(random.random(shape) < density)

    def test_inclusive_prefix_and_independent_rows(self):
        self.check_parity(np.array([[1, 0, 1, 1, 0, 1],
                                    [0, 1, 0, 0, 1, 0]], dtype=bool))

    def test_uint8_and_int16_accumulation_boundaries(self):
        for dtype in (np.bool_, np.uint8):
            with self.subTest(dtype=dtype):
                self.check_parity(np.ones((2, 65539), dtype=dtype))

    def test_int32_cumulative_overflow_preserves_parity(self):
        maximum = np.iinfo(np.int32).max
        minimum = np.iinfo(np.int32).min
        events = np.array([[maximum, 1, 1, maximum, 1, 1],
                           [minimum, -1, -1, minimum, -1, 1]], dtype=np.int32)
        totals = np.cumsum(events, axis=1, dtype=np.int64)
        self.assertTrue(np.any(totals > maximum))
        self.assertTrue(np.any(totals < minimum))
        self.check_parity(events)

    def test_noncontiguous_input(self):
        random = np.random.default_rng(29)
        events = (random.random((6, 520)) < 0.5)[:, ::2]
        self.assertFalse(events.flags.c_contiguous)
        self.check_parity(events)


class ActiveCellsTests(unittest.TestCase):
    def check_active_cells(self, field, slab):
        before = field.clone()
        expected = active_cells_reference(field.numpy())
        actual = CORE.active_cells(field, slab=slab)
        self.assertIsInstance(actual, int)
        self.assertEqual(actual, expected)
        self.assertTrue(torch.equal(field, before), "active_cells mutated input")

    def test_random_empty_full_singleton_and_slab_boundaries(self):
        random = np.random.default_rng(9950)
        for shape in ((1, 1, 1), (1, 4, 5), (4, 1, 5), (4, 5, 1),
                      (2, 2, 2), (8, 5, 6), (9, 6, 5), (10, 5, 6), (18, 4, 5)):
            for density in (0.0, 0.2, 0.5, 1.0):
                field = torch.from_numpy(random.random(shape) < density)
                for slab in (1, 2, 3, 8, 64):
                    with self.subTest(shape=shape, density=density, slab=slab):
                        self.check_active_cells(field, slab)
                self.assertEqual(CORE.active_cells(field), active_cells_reference(field.numpy()))

    def test_all_256_single_cell_configurations(self):
        for pattern in range(256):
            with self.subTest(pattern=pattern):
                field = torch.tensor(
                    [bool(pattern & (1 << bit)) for bit in range(8)],
                    dtype=torch.bool, device="cpu",
                ).reshape(2, 2, 2)
                self.assertEqual(CORE.active_cells(field), int(pattern not in (0, 255)))
                self.check_active_cells(field, 8)

    def test_noncontiguous_input(self):
        random = np.random.default_rng(41)
        field = torch.from_numpy(random.random((12, 7, 9)) < 0.5).permute(2, 1, 0)
        self.assertFalse(field.is_contiguous())
        for slab in (1, 3, 8, 64):
            with self.subTest(slab=slab):
                self.check_active_cells(field, slab)


if __name__ == "__main__":
    print(f"CPU-only core under test: {SOURCE}", flush=True)
    unittest.main()
