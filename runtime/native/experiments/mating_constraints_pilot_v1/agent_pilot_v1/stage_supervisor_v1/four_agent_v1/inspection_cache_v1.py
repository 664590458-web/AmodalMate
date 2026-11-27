import copy
from contextvars import ContextVar
import json
import os
from pathlib import Path

from common import object_hash


ACTIVE = ContextVar('independent_inspection_reuse', default=None)


class Checkpoints:
    def __init__(self, directory, binding, maximum_records=512):
        self.binding = object_hash(binding)
        self.directory = Path(directory) / self.binding if directory is not None else None
        self.maximum_records = maximum_records
        self.values = {}
        self.hits = 0
        self.writes = 0
        self.invalid = 0
        if self.directory is not None:
            if self.directory.resolve() != self.directory.absolute():
                raise ValueError('Inspection checkpoint paths cannot traverse symlinks')
            self.directory.mkdir(parents=True, exist_ok=True)

    def evaluate(self, name, arguments, function):
        key = object_hash(dict(binding=self.binding, name=name, arguments=arguments))
        if key in self.values:
            self.hits += 1
            return copy.deepcopy(self.values[key])
        path = self.directory / (key + '.json') if self.directory is not None else None
        if path is not None and path.exists():
            try:
                if path.is_symlink() or path.stat().st_size > 4 * 1024 ** 2:
                    raise ValueError('Invalid independent checkpoint file')
                record = json.loads(path.read_text())
                if (record['key'] != key or record['binding'] != self.binding
                        or object_hash(record['value']) != record['value_sha256']):
                    raise ValueError('Checkpoint content or binding changed')
                self.values[key] = record['value']
                self.hits += 1
                return copy.deepcopy(record['value'])
            except (ValueError, KeyError, OSError):
                self.invalid += 1
        value = function()
        try:
            encoded = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            return value
        if len(encoded) > 4 * 1024 ** 2 or len(self.values) >= self.maximum_records:
            return value
        self.values[key] = copy.deepcopy(value)
        if path is not None:
            record = dict(key=key, binding=self.binding, value=value, value_sha256=object_hash(value))
            temporary = path.with_suffix('.tmp-%d' % os.getpid())
            try:
                with temporary.open('x') as stream:
                    json.dump(record, stream, allow_nan=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(path)
                self.writes += 1
            finally:
                temporary.unlink(missing_ok=True)
        return value

    def invalidate(self):
        self.values.clear()
        if self.directory is not None:
            for path in self.directory.iterdir():
                if path.is_file() or path.is_symlink():
                    path.unlink()


def checkpoint(name, arguments, function):
    preparation = ACTIVE.get()
    if preparation is None:
        return function()
    preparation.validate_context()
    return preparation.checkpoints.evaluate(name, arguments, function)


def mesh_check(name, original, modified, arguments, function):
    if ACTIVE.get() is None:
        return function()
    from geometry_preparation_v1 import mesh_key
    return checkpoint(name, dict(before=mesh_key(original)[0], after=mesh_key(modified)[0],
        arguments=arguments), function)


def difference(left, right):
    preparation = ACTIVE.get()
    return left - right if preparation is None else preparation.difference(left, right)


def difference_volume(left, right, expression=None):
    preparation = ACTIVE.get()
    identities = preparation.solid_identities(left, right) if preparation is not None else None
    calculate = lambda: abs(float((difference(left, right) if expression is None else expression).volume()))
    return calculate() if identities is None else checkpoint('difference_volume', identities, calculate)
