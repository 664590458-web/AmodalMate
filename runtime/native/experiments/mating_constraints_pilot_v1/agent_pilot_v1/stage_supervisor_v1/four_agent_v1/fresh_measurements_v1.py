from contextlib import contextmanager
from contextvars import ContextVar

from unattended_worker_v1 import measurement_scope as original_scope


ACTIVE = ContextVar('fresh_measurements_v1_active', default=False)


@contextmanager
def measurement_scope():
    if ACTIVE.get():
        yield
        return
    token = ACTIVE.set(True)
    try:
        with original_scope():
            yield
    finally:
        ACTIVE.reset(token)
