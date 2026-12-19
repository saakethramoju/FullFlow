"""Turn LLVM modules into machine code for this computer."""

from __future__ import annotations

import ctypes

try:
    import llvmlite.binding as llvm
    from llvmlite import ir
except ImportError:  # pragma: no cover - platforms without llvmlite wheels
    llvm = None
    ir = None

from . import cache


_ready = False
_machine_name = None


def available():
    return llvm is not None


def _start():
    global _ready
    if not _ready:
        llvm.initialize_native_target()
        llvm.initialize_native_asmprinter()
        _ready = True


def machine():
    """A target machine for this CPU. Each engine owns its own."""
    _start()
    target = llvm.Target.from_default_triple()
    return target.create_target_machine(
        opt=3, cpu=llvm.get_host_cpu_name(), features=llvm.get_host_cpu_features().flatten(), jit=True)


def new_module(name):
    module = ir.Module(name)
    module.triple = llvm.get_default_triple()
    return module


def identity():
    """What, besides its text, decides the machine code of a program."""
    global _machine_name
    if _machine_name is None:
        import llvmlite

        _start()

        _machine_name = "|".join((
            llvmlite.__version__, ".".join(str(part) for part in llvm.llvm_version_info),
            llvm.get_default_triple(), llvm.get_host_cpu_name(), llvm.get_host_cpu_features().flatten()))
    return _machine_name


class Library:
    """Compiled code and the engine that keeps it alive."""

    def __init__(self, module, speed=2):
        """``module`` is an ``ir.Module`` or its text."""
        tm = machine()
        text = module if isinstance(module, str) else str(module)
        key = cache.name(text, f"{identity()}|{speed}")
        kept = cache.load(key)
        parsed = llvm.parse_assembly(text)
        if kept is None:
            parsed.verify()
            options = llvm.create_pipeline_tuning_options(speed_level=speed)
            builder = llvm.create_pass_builder(tm, options)
            builder.getModulePassManager().run(parsed, builder)
        made = []
        self.module = parsed
        self.engine = llvm.create_mcjit_compiler(parsed, tm)
        # The engine asks for finished code before it compiles, and hands over what it compiled.
        self.engine.set_object_cache(lambda _, code: made.append(bytes(code)), lambda _: kept)
        self.engine.finalize_object()
        if kept is None and made:
            cache.save(key, made[0])

    def function(self, name, restype, *argtypes):
        address = self.engine.get_function_address(name)
        if not address:
            raise KeyError(name)
        return ctypes.CFUNCTYPE(restype, *argtypes)(address)

    def set_pointer(self, name, address):
        """Point the global pointer ``name`` at ``address``."""
        where = self.engine.get_global_value_address(name)
        ctypes.c_void_p.from_address(where).value = address
