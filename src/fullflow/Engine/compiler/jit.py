"""Turn LLVM modules into machine code for this computer."""

from __future__ import annotations

import ctypes

try:
    import llvmlite.binding as llvm
    from llvmlite import ir
except ImportError:  # pragma: no cover - platforms without llvmlite wheels
    llvm = None
    ir = None


_ready = False


def available():
    return llvm is not None


def machine():
    """A target machine for this CPU. Each engine owns its own."""
    global _ready
    if not _ready:
        llvm.initialize_native_target()
        llvm.initialize_native_asmprinter()
        _ready = True
    target = llvm.Target.from_default_triple()
    return target.create_target_machine(
        opt=3, cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten(), jit=True)


def new_module(name):
    module = ir.Module(name)
    module.triple = llvm.get_default_triple()
    return module


class Library:
    """Compiled code and the engine that keeps it alive."""

    def __init__(self, module, speed=2):
        tm = machine()
        parsed = llvm.parse_assembly(str(module))
        parsed.verify()
        options = llvm.create_pipeline_tuning_options(speed_level=speed)
        builder = llvm.create_pass_builder(tm, options)
        builder.getModulePassManager().run(parsed, builder)
        self.module = parsed
        self.engine = llvm.create_mcjit_compiler(parsed, tm)
        self.engine.finalize_object()

    def function(self, name, restype, *argtypes):
        address = self.engine.get_function_address(name)
        if not address:
            raise KeyError(name)
        return ctypes.CFUNCTYPE(restype, *argtypes)(address)

    def set_pointer(self, name, address):
        """Point the global pointer ``name`` at ``address``."""
        where = self.engine.get_global_value_address(name)
        ctypes.c_void_p.from_address(where).value = address
