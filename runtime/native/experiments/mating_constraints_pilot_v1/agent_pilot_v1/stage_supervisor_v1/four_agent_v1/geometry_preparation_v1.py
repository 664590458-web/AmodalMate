from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import threading

import numpy as np

from common import HERE, SUP, digest, object_hash
from inspection_cache_v1 import ACTIVE, Checkpoints


POLICY = 'geometry_preparation_v1'
_LOCK = threading.RLock()
_ACTIVE = False


def policy_binding():
    paths = (HERE / 'geometry_preparation_v1.py', HERE / 'inspection_cache_v1.py',
        HERE / 'inspection_worker_v1.py', HERE / 'roundoff_worker_v1.py',
        HERE / 'repair_comparison.py', HERE / 'structure_guard.py', HERE / 'regions.py',
        HERE / 'autonomous.py', HERE / 'stage_worker.py',
        SUP / 'ball_socket_mm_v1/mating.py', SUP / 'drawer_housing_v1/containment_geometry.py')
    return dict(version=POLICY, scope='one_independent_repair_inspection',
        original_preparation_and_checks=object_hash({str(path): digest(path) for path in paths}),
        result_cache='content_bound_independent_subchecks', cross_process_cache='completed_subchecks_only',
        geometry_thresholds_changed=False, automatic_acceptance=False)


def mesh_key(mesh):
    checksum = hashlib.sha256()
    size = 0
    for values in (mesh.vertices, mesh.faces):
        array = np.ascontiguousarray(values)
        checksum.update(str((array.dtype.str, array.shape)).encode())
        checksum.update(memoryview(array).cast('B'))
        size += array.nbytes
    return checksum.hexdigest(), size


class Preparation:
    def __init__(self, context, solid_factory, query_factory, max_entries=16,
            solid_bytes=2 * 1024 ** 3, query_bytes=4 * 1024 ** 3,
            checkpoint_directory=None, checkpoint_binding=None):
        self.context = context
        self.context_hash = object_hash(context)
        self.solid_factory, self.query_factory = solid_factory, query_factory
        self.max_entries = max_entries
        self.budgets = dict(solid=solid_bytes, query=query_bytes)
        self.caches = dict(solid=OrderedDict(), query=OrderedDict())
        self.retained = dict(solid=0, query=0)
        self.active = True
        self.checkpoints = Checkpoints(checkpoint_directory, checkpoint_binding or context)
        self.expressions = OrderedDict()
        self.expression_bytes = 0
        self.expression_limit = 512 * 1024 ** 2
        self.stats = dict(solid_requests=0, solid_builds=0, solid_hits=0,
            query_requests=0, query_builds=0, query_hits=0, lazy_query_handles=0,
            context_invalidations=0, evictions=0, exact_array_hashing=True,
            acceptance_results_cached=False, cross_process_reuse=checkpoint_directory is not None,
            difference_builds=0, difference_hits=0,
            bounds=dict(max_entries_per_kind=max_entries, estimated_solid_input_bytes=solid_bytes,
                estimated_query_storage_bytes=query_bytes, hard_RSS_limit=False))

    def clear(self):
        for kind in self.caches:
            self.caches[kind].clear()
            self.retained[kind] = 0
        self.expressions.clear()
        self.expression_bytes = 0

    def close(self):
        self.clear()
        self.active = False

    def validate_context(self):
        if not self.active:
            raise RuntimeError('Geometry preparation cannot escape its inspection')
        current = object_hash(self.context)
        if current != self.context_hash:
            self.clear()
            self.context_hash = current
            self.stats['context_invalidations'] += 1
            self.checkpoints = Checkpoints(None, self.context)

    def prepared(self, kind, mesh):
        self.validate_context()
        identity, size = mesh_key(mesh)
        cache = self.caches[kind]
        self.stats[kind + '_requests'] += 1
        if identity in cache:
            cache.move_to_end(identity)
            self.stats[kind + '_hits'] += 1
            return cache[identity][0]
        weight = size if kind == 'solid' else len(mesh.faces) * (9 + 3 + 3) * 8
        while cache and (len(cache) >= self.max_entries or self.retained[kind] + weight > self.budgets[kind]):
            _, (_, removed) = cache.popitem(last=False)
            self.retained[kind] -= removed
            self.stats['evictions'] += 1
            if kind == 'solid':
                self.expressions.clear()
                self.expression_bytes = 0
        factory = self.solid_factory if kind == 'solid' else self.query_factory
        result = factory(mesh)
        self.stats[kind + '_builds'] += 1
        if weight <= self.budgets[kind] and self.max_entries > 0:
            cache[identity] = (result, weight)
            self.retained[kind] += weight
        return result

    def solid_identities(self, left, right):
        self.validate_context()
        identities = {id(value[0]): key for key, value in self.caches['solid'].items()}
        if id(left) in identities and id(right) in identities:
            return [identities[id(left)], identities[id(right)]]
        return None

    def difference(self, left, right):
        identities = self.solid_identities(left, right)
        if identities is None:
            return left - right
        key = tuple(identities)
        if key in self.expressions:
            self.expressions.move_to_end(key)
            self.stats['difference_hits'] += 1
            return self.expressions[key][0]
        result = left - right
        weight = result.num_tri() * 96
        self.stats['difference_builds'] += 1
        if weight <= self.expression_limit:
            while self.expressions and self.expression_bytes + weight > self.expression_limit:
                _, (_, removed) = self.expressions.popitem(last=False)
                self.expression_bytes -= removed
            if len(self.expressions) >= 16:
                _, (_, removed) = self.expressions.popitem(last=False)
                self.expression_bytes -= removed
            self.expressions[key] = (result, weight)
            self.expression_bytes += weight
        return result

    def solid(self, mesh):
        return self.prepared('solid', mesh)

    def query(self, mesh):
        if not self.active:
            raise RuntimeError('Geometry preparation cannot escape its inspection')
        self.stats['lazy_query_handles'] += 1
        return LazyQuery(self, mesh)


class LazyQuery:
    def __init__(self, preparation, mesh):
        self.preparation, self.mesh = preparation, mesh

    def closest(self, points):
        self.preparation.validate_context()
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        arguments = dict(mesh=mesh_key(self.mesh)[0], points=points.tolist())
        result = self.preparation.checkpoints.evaluate('closest_points', arguments,
            lambda: [value.tolist() for value in self.preparation.prepared('query', self.mesh).closest(points)])
        return np.asarray(result[0], dtype=float), np.asarray(result[1], dtype=float), np.asarray(result[2], dtype=int)


@contextmanager
def inspection_scope(context, checkpoint_directory=None, checkpoint_binding=None):
    global _ACTIVE
    import adapters
    import mating
    import regions
    import repair_comparison
    import structure_guard
    from autonomous import SurfaceQuery
    modules = (adapters, mating, regions, repair_comparison, structure_guard)
    with _LOCK:
        if _ACTIVE:
            raise RuntimeError('Nested geometry preparation scopes are forbidden')
        original = regions.solid
        if any(module.solid is not original for module in modules) or structure_guard.SurfaceQuery is not SurfaceQuery:
            raise RuntimeError('Unexpected inspector dependency binding')
        preparation = Preparation(context, original, SurfaceQuery,
            checkpoint_directory=checkpoint_directory, checkpoint_binding=checkpoint_binding)
        bindings = [(module, 'solid', module.solid) for module in modules]
        bindings.append((structure_guard, 'SurfaceQuery', structure_guard.SurfaceQuery))
        _ACTIVE = True
        token = ACTIVE.set(preparation)
        try:
            for module in modules:
                module.solid = preparation.solid
            structure_guard.SurfaceQuery = preparation.query
            yield preparation
        finally:
            preparation.stats.update(checkpoint_hits=preparation.checkpoints.hits,
                checkpoint_writes=preparation.checkpoints.writes, invalid_checkpoints=preparation.checkpoints.invalid)
            ACTIVE.reset(token)
            for module, name, value in reversed(bindings):
                setattr(module, name, value)
            preparation.close()
            _ACTIVE = False
