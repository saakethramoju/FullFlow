"""Turn LLVM modules into machine code for this computer."""

from __future__ import annotations

import ctypes
import re
import threading
import time

try:
    import llvmlite.binding as llvm
    from llvmlite import ir
except (ImportError, OSError):  # Missing wheel or native library.
    llvm = None
    ir = None

from . import cache


_ready = False
_machine_name = None
# A build that a solve waits for goes ahead of the builds made on a thread of their own:
# it holds this from start to end, and they pass through it between two pieces of LLVM's work.
_front = threading.RLock()
_behind = threading.local()


# True while the builds that stand behind are to stop: one in the middle of its work gives up.
abandon = False


class Abandoned(Exception):
    """A build that stands behind was given up between two pieces of LLVM's work."""


def stand_behind() -> None:
    """Builds made on this thread let the builds of every other thread go first."""
    _behind.does = True


def _let_pass(behind) -> None:
    if behind:
        if abandon:
            raise Abandoned
        with _front:
            pass

# The first build of a program is a quick one: next to no time goes into making the code
# fast, so a script that runs once does not wait for speed it will not use. The thorough
# build is made when the code has run long enough to pay for it, and gives the same
# numbers. False makes every build thorough at once.
QUICK = True
# The rows of a model are where a solve spends its time, so their first build is a tidy
# one. It does the few things to the code that cost least for what they give: values kept
# in registers where the code as written keeps them in memory, simple rewrites, and jumps
# that lead nowhere taken out. Its machine code is then made at this level, the first at
# which registers are given out with care.
_TIDY_PASSES = ("sroa", "instruction_combine", "simplify_cfg")
_TIDY_LEVEL = 1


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


def machine(level=3):
    """A target machine for this CPU that makes code at ``level``. Each engine owns its own."""
    _start()
    target = llvm.Target.from_default_triple()
    return target.create_target_machine(
        opt=level, cpu=llvm.get_host_cpu_name(),
        features=llvm.get_host_cpu_features().flatten(), jit=True)


_tidy_known = None
# The same passes as an older llvmlite names them, where it has not all of them under the names above.
_TIDY_PASSES_BEFORE = ("sroa", "instruction_combining", "cfg_simplification")


def tidies():
    """Whether this llvmlite has the passes of a tidy build: "now", "before" for its older way of running them, or False."""
    global _tidy_known
    if _tidy_known is None:
        _tidy_known = False
        for way, make, names in (("now", "create_new_module_pass_manager", _TIDY_PASSES),
                                 ("before", "create_module_pass_manager", _TIDY_PASSES_BEFORE)):
            try:
                manager = getattr(llvm, make)()
            except Exception:
                continue
            if all(hasattr(manager, f"add_{name}_pass") for name in names):
                _tidy_known = way
                break
    return _tidy_known


def _tidy(parsed, tm) -> None:
    """Run the passes of a tidy build on the module ``parsed``."""
    if tidies() == "before":
        manager = llvm.create_module_pass_manager()
        for name in _TIDY_PASSES_BEFORE:
            getattr(manager, f"add_{name}_pass")()
        manager.run(parsed)
        return
    manager = llvm.create_new_module_pass_manager()
    for name in _TIDY_PASSES:
        getattr(manager, f"add_{name}_pass")()
    manager.run(parsed, llvm.create_pass_builder(tm, llvm.create_pipeline_tuning_options(speed_level=0)))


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

    ``thorough`` is False for a first build, which is a quick one, or a ``tidy``
    one. Its ``text`` is then kept for the thorough build, which is kept in the
    folder of kept code as ``name``. ``seconds`` is how long the first build took,
    or None where it was loaded.
    """

    def __init__(self, module, speed=2, quick=False, tidy=False):
        """``module`` is an ``ir.Module`` or its text.

        ``quick`` allows a first build where no thorough one is kept, and ``tidy``
        makes that first build a tidy one.
        """
        text = module if isinstance(module, str) else str(module)
        behind = getattr(_behind, "does", False)
        if not behind:
            _front.acquire()
        try:
            self._build(text, speed, quick, tidy, behind)
        finally:
            if not behind:
                _front.release()

    def _build(self, text, speed, quick, tidy, behind):
        _name_routines(text)
        key = cache.name(text, f"{identity()}|{speed}")
        # What the thorough build of this text is kept as.
        self.name = key
        kept = cache.load(key)
        self.thorough = kept is not None or not (quick and QUICK)
        self.tidy = not self.thorough and tidy and bool(tidies())
        self.text, self.seconds, self.size = None, None, len(text)
        first_key = cache.name(text, f"{identity()}|{'tidy' if self.tidy else 'quick'}")
        if not self.thorough:
            key, kept, self.text = first_key, cache.load(first_key), text
        tm = machine(3 if self.thorough else _TIDY_LEVEL if self.tidy else 0)
        started = time.perf_counter()
        _let_pass(behind)
        parsed = llvm.parse_assembly(text)
        if kept is None:
            parsed.verify()
            _let_pass(behind)
            if self.thorough:
                options = llvm.create_pipeline_tuning_options(speed_level=speed)
                builder = llvm.create_pass_builder(tm, options)
                builder.getModulePassManager().run(parsed, builder)
            elif self.tidy:
                _tidy(parsed, tm)
        made = []
        self.module = parsed
        _let_pass(behind)
        self.engine = llvm.create_mcjit_compiler(parsed, tm)
        # The engine asks for finished code before it compiles, and hands over what it compiled.
        self.engine.set_object_cache(lambda _, code: made.append(bytes(code)), lambda _: kept)
        self.engine.finalize_object()
        if kept is None and made:
            cache.save(key, made[0])
            if self.thorough:
                # The first builds of the same program have had their use.
                for kind in ("quick", "tidy"):
                    cache.remove(cache.name(text, f"{identity()}|{kind}"))
        if not self.thorough and kept is None:
            self.seconds = time.perf_counter() - started

    def function(self, name, restype, *argtypes):
        address = self.engine.get_function_address(name)
        if not address:
            raise KeyError(name)
        return ctypes.CFUNCTYPE(restype, *argtypes)(address)

    def set_pointer(self, name, address):
        """Point the global pointer ``name`` at ``address``."""
        where = self.engine.get_global_value_address(name)
        ctypes.c_void_p.from_address(where).value = address
