import ctypes
import runpy
import sys

sys.path[:0] = ['/numeric', '/vendor']
library = ctypes.CDLL('libseccomp.so.2')
library.seccomp_init.argtypes = [ctypes.c_uint32]
library.seccomp_init.restype = ctypes.c_void_p
library.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
library.seccomp_syscall_resolve_name.restype = ctypes.c_int
library.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
library.seccomp_load.argtypes = [ctypes.c_void_p]
library.seccomp_release.argtypes = [ctypes.c_void_p]
class ArgumentComparison(ctypes.Structure):
    _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_uint), ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]


library.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
                                         ctypes.POINTER(ArgumentComparison)]
context = library.seccomp_init(0x7fff0000)
if not context:
    raise RuntimeError('No seccomp context')
for name in ['fork', 'vfork', 'execve', 'execveat', 'ptrace', 'mount', 'unshare', 'setns']:
    number = library.seccomp_syscall_resolve_name(name.encode())
    if number >= 0 and library.seccomp_rule_add(context, 0x00050001, number, 0) != 0:
        raise RuntimeError('Cannot install process restrictions')
comparison = ArgumentComparison(0, 7, 0x10000, 0)
if library.seccomp_rule_add_array(context, 0x00050001, library.seccomp_syscall_resolve_name(b'clone'), 1, ctypes.byref(comparison)) != 0:
    raise RuntimeError('Cannot restrict process clones')
number = library.seccomp_syscall_resolve_name(b'clone3')
if number >= 0 and library.seccomp_rule_add(context, 0x00050026, number, 0) != 0:
    raise RuntimeError('Cannot restrict clone3')
if library.seccomp_load(context) != 0:
    raise RuntimeError('Cannot load process restrictions')
library.seccomp_release(context)
runpy.run_path('/program.py', run_name='__main__')
