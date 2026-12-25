"""Turn LLVM modules into machine code for this computer."""

from __future__ import annotations

import ctypes
import re
import threading
import time
from contextlib import contextmanager

try:
    import llvmlite.binding as llvm
    from llvmlite import ir
except (ImportError, OSError):  # Missing wheel or native library.
    llvm = None
    ir = None

from fullflow.Engine import interrupts

from . import cache


_ready = False
_machine_name = None
# A build that a solve waits for goes ahead of the builds made on a thread of their own. No
# lock says so: a solve reads the model's own code while it makes its code, and a lock held
# over that could be waited for by whatever that code waits for. The thread only looks at
# how many such builds are under way, in any thread, and begins no piece of LLVM's work
# while there is one, nor for a moment after the last: a solve makes its code in several
# places before its first step, a few thousandths of a second apart.
_sessions = set()
_back_until = 0.0
_MOMENT = 0.3
# Thorough code made in this process and not kept in a folder: its name -> the machine code,
# for the next program of the same text, and how many bytes of it are held at most.
_recent = {}
_RECENT_BYTES = 8 << 20


def let_pass(stopped) -> bool:
    """Wait until no build that a solve waits for is under way, or was a moment ago.

    False when ``stopped()`` came true first: whoever waits is to end.
    """
    while not stopped():
        if not _sessions and time.monotonic() >= _back_until:
            return True
        time.sleep(0.01)
    return False


@contextmanager
def in_front():
    """What is built inside goes ahead of the builds made on a thread of their own.

    Ctrl-C is held back until it is built: llvmlite frees what a build used in
    functions that an interrupt cannot leave, where Python would print it and go on.
    """
    global _back_until
    session = object()
    try:
        interrupts.hold(session)
        # Added and taken out in one step each: an error between two lines leaves no session behind.
        _sessions.add(session)
        yield
    finally:
        _sessions.discard(session)
        _back_until = time.monotonic() + _MOMENT
        interrupts.release(session)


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
# The rows of a very large model get a quick first build all the same: machine code of tidied
# code takes LLVM longer than in proportion to its length, twice as long as everything else
# of a first solve for a model of three thousand unknowns. The length is that of the program text.
_TIDY_SIZE = 3_000_000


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


# The program whose routines were named last.
_routines_of = None


def _name_routines(text):
    """Tell the linker where each routine a program names is."""
    global _routines_of
    if text is _routines_of:
        return
    for name in set(_NAMED.findall(text)) - _known:
        address = math_address(name)
        if address is None:
            raise LookupError(f"no math routine {name!r} in the C library")
        llvm.add_symbol(ROUTINE + name, address)
        _known.add(name)
    # Said only now: another thread with the same text must not go on before its routines are named.
    _routines_of = text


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


def _remember(key, code) -> None:
    """Keep thorough code that no folder keeps, for the next program of the same text in this process."""
    _recent[key] = code
    while len(_recent) > 1 and sum(map(len, _recent.values())) > _RECENT_BYTES:
        del _recent[next(iter(_recent))]


_triple = None


def triple():
    """What LLVM calls the machine this runs on.

    Asked of LLVM once: reading a program must not wait for LLVM, which may be
    making another program's code on a thread of its own.
    """
    global _triple
    if _triple is None:
        _start()
        _triple = llvm.get_default_triple()
    return _triple


def new_module(name):
    module = ir.Module(name)
    module.triple = triple()
    return module


_empty = None
# The name of the one function every program has.
ENTRY = "run"
# Whether kept machine code is loaded without its program text; see ``Library._build``.
_bare = True


def _nothing() -> str:
    """The text of a module that holds nothing, for the machine this runs on."""
    global _empty
    if _empty is None:
        _empty = str(new_module("fullflow"))
    return _empty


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
        with in_front():
            for _ in self._build(text, speed, quick, tidy):
                pass

    @classmethod
    def in_pieces(cls, text, names=()):
        """(a Library still to be made, the pieces of making its thorough build).

        Each ``next`` of the pieces is one stretch of LLVM's work; the Library is
        whole when they are through. ``names`` are the function and the pointers
        its user will ask for: where they are is found with the last piece, so
        that whoever takes the code up asks LLVM for nothing.
        """
        made = cls.__new__(cls)
        return made, made._build(text, 2, False, False, names)

    def _build(self, text, speed, quick, tidy, names=()):
        """Make the code, a piece of LLVM's work at a time."""
        self.where = {}
        _name_routines(text)
        key = cache.name(text, f"{identity()}|{speed}")
        # What the thorough build of this text is kept as.
        self.name = key
        kept = cache.load(key)
        if kept is None:
            kept = _recent.get(key)
        self.thorough = kept is not None or not (quick and QUICK)
        self.tidy = not self.thorough and tidy and len(text) <= _TIDY_SIZE and bool(tidies())
        self.text, self.seconds, self.size = None, None, len(text)
        first_key = cache.name(text, f"{identity()}|{'tidy' if self.tidy else 'quick'}")
        if not self.thorough:
            key, kept, self.text = first_key, cache.load(first_key), text
        tm = machine(3 if self.thorough else _TIDY_LEVEL if self.tidy else 0)
        started = time.perf_counter()
        yield
        # Machine code that is kept needs no program text: the engine is given a module with
        # nothing in it and takes the kept code in its place. Parsing the text was most of
        # what loading kept code took.
        bare = kept is not None and _bare
        parsed = llvm.parse_assembly(_nothing() if bare else text)
        if kept is None:
            parsed.verify()
            yield
            if self.thorough:
                options = llvm.create_pipeline_tuning_options(speed_level=speed)
                builder = llvm.create_pass_builder(tm, options)
                builder.getModulePassManager().run(parsed, builder)
            elif self.tidy:
                _tidy(parsed, tm)
        made = []
        self.module = parsed
        yield
        self.engine = llvm.create_mcjit_compiler(parsed, tm)
        # The engine asks for finished code before it compiles, and hands over what it compiled.
        self.engine.set_object_cache(lambda _, code: made.append(bytes(code)), lambda _: kept)
        self.engine.finalize_object()
        if bare and not self.engine.get_function_address(ENTRY):
            # The engine of this system finds nothing in kept code that comes without its text:
            # the text is parsed, as it always was, here and from now on.
            if f'@"{ENTRY}"' in text or f"@{ENTRY}(" in text:
                globals()["_bare"] = False
            self.module = llvm.parse_assembly(text)
            # An engine keeps the machine it was made with for itself: the new one gets another.
            again = machine(3 if self.thorough else _TIDY_LEVEL if self.tidy else 0)
            self.engine = llvm.create_mcjit_compiler(self.module, again)
            self.engine.set_object_cache(lambda _, code: None, lambda _: kept)
            self.engine.finalize_object()
        if kept is None and made:
            if not cache.save(key, made[0]) and self.thorough:
                _remember(key, made[0])
            if self.thorough:
                # The first builds of the same program have had their use.
                for kind in ("quick", "tidy"):
                    cache.remove(cache.name(text, f"{identity()}|{kind}"))
        if not self.thorough and kept is None:
            self.seconds = time.perf_counter() - started
        for name in names:
            self._place(name)

    def _place(self, name):
        """Where the function or the global pointer ``name`` is; 0 where the code has none."""
        found = self.where.get(name)
        if found is None:
            if name.startswith("()"):
                found = self.engine.get_function_address(name[2:])
            else:
                found = self.engine.get_global_value_address(name)
            self.where[name] = found
        return found

    def function(self, name, restype, *argtypes):
        address = self._place("()" + name)
        if not address:
            raise KeyError(name)
        return ctypes.CFUNCTYPE(restype, *argtypes)(address)

    def set_pointer(self, name, address):
        """Point the global pointer ``name`` at ``address``."""
        ctypes.c_void_p.from_address(self._place(name)).value = address
