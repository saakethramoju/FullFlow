"""Turn LLVM modules into machine code for this computer."""

from __future__ import annotations

import ctypes
import re
import time

try:
    import llvmlite.binding as llvm
    from llvmlite import ir
except ImportError:  # pragma: no cover - platforms without llvmlite wheels
    llvm = None
    ir = None

from . import cache


_ready = False
_machine_name = None

# The first build of a program is a quick one: next to no time goes into making the code
# fast, so a script that runs once does not wait for speed it will not use. The thorough
# build is made when the code has run long enough to pay for it, and gives the same
# numbers. False makes every build thorough at once.
QUICK = True
# A thorough build takes about this many times as long as a quick one,
_THOROUGH = 9.0
# or this many seconds for each character of the program, where the quick one was not timed.
_SECONDS_A_CHARACTER = 0.5e-6


# Compiled code calls the C library's math routines by names of its own. An optimizer that
# knows a call is ``pow`` or ``sin`` may get the value another way, a square root in place of
# a power or a sine and cosine as one call, and then a quick build and a thorough one would
# differ in the last digit. Under these names every build makes the same calls.
ROUTINE = "fullflow_"
_NAMED = re.compile(r'@"?' + ROUTINE + r"(\w+)")
_addresses = {}
_calls = {}
_known = set()


def _math_libraries():
    """The C libraries that hold the math routines Python itself calls."""
    import ctypes.util
    import sys

    names = ("ucrtbase", "msvcrt") if sys.platform == "win32" else (None, ctypes.util.find_library("m"))
    found = []
    for name in names:
        try:
            found.append(ctypes.CDLL(name))
        except (OSError, TypeError):
            pass
    return found


def math_address(name):
    """Address of the C library's ``name`` for numbers, or None."""
    if name not in _addresses:
        address = None
        if "" not in _addresses:
            _addresses[""] = _math_libraries()
        for library in _addresses[""]:
            try:
                address = ctypes.cast(getattr(library, name), ctypes.c_void_p).value
            except AttributeError:
                continue
            if address:
                break
        _addresses[name] = address or None
    return _addresses[name]


def routine(name):
    """The name compiled code calls the C library's ``name`` by, or None where it has none."""
    return ROUTINE + name if math_address(name) is not None else None


def math_value(name, *numbers):
    """What the C library's ``name`` gives for ``numbers``: what compiled code would get."""
    key = (name, len(numbers))
    call = _calls.get(key)
    if call is None:
        kind = ctypes.CFUNCTYPE(ctypes.c_double, *[ctypes.c_double] * len(numbers))
        call = _calls[key] = kind(math_address(name))
    return call(*numbers)


def _name_routines(text):
    """Tell the linker where each routine a program names is."""
    for name in set(_NAMED.findall(text)) - _known:
        address = math_address(name)
        if address is None:
            raise LookupError(f"no math routine {name!r} in the C library")
        llvm.add_symbol(ROUTINE + name, address)
        _known.add(name)


def available():
    return llvm is not None


def _start():
    global _ready
    if not _ready:
        llvm.initialize_native_target()
        llvm.initialize_native_asmprinter()
        _ready = True


def machine(thorough=True):
    """A target machine for this CPU. Each engine owns its own."""
    _start()
    target = llvm.Target.from_default_triple()
    return target.create_target_machine(
        opt=3 if thorough else 0, cpu=llvm.get_host_cpu_name(),
        features=llvm.get_host_cpu_features().flatten(), jit=True)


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
    """Compiled code and the engine that keeps it alive.

    ``thorough`` is False for a quick build. Its ``text`` is then kept for the thorough
    build, which is expected to take ``cost`` seconds.
    """

    def __init__(self, module, speed=2, quick=False):
        """``module`` is an ``ir.Module`` or its text. ``quick`` allows a quick build where no thorough one is kept."""
        text = module if isinstance(module, str) else str(module)
        _name_routines(text)
        key = cache.name(text, f"{identity()}|{speed}")
        kept = cache.load(key)
        self.thorough = kept is not None or not (quick and QUICK)
        self.text, self.cost = None, 0.0
        quick_key = cache.name(text, f"{identity()}|quick")
        if not self.thorough:
            key, kept, self.text = quick_key, cache.load(quick_key), text
        tm = machine(self.thorough)
        started = time.perf_counter()
        parsed = llvm.parse_assembly(text)
        if kept is None:
            parsed.verify()
            if self.thorough:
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
            if self.thorough:
                # The quick code of the same program has had its use.
                cache.remove(quick_key)
        if not self.thorough:
            self.cost = (_THOROUGH * (time.perf_counter() - started) if kept is None
                         else _SECONDS_A_CHARACTER * len(text))

    def function(self, name, restype, *argtypes):
        address = self.engine.get_function_address(name)
        if not address:
            raise KeyError(name)
        return ctypes.CFUNCTYPE(restype, *argtypes)(address)

    def set_pointer(self, name, address):
        """Point the global pointer ``name`` at ``address``."""
        where = self.engine.get_global_value_address(name)
        ctypes.c_void_p.from_address(where).value = address
