"""Read Python functions and turn the parts that depend on numbers into code.

The reader walks a function's syntax tree once per call site. Anything already
known when a solve starts (``self``, wiring, shapes, options, loops over fixed
lists) is run directly in Python. What depends on numbers becomes code through
an emitter: ``Scalar`` and ``Array`` values stand for runtime numbers, every
other Python object is a known value. Branches and loops on runtime numbers
stay branches and loops.
"""

from __future__ import annotations

import __future__
import array
import ast
import collections
import functools
import itertools
import builtins
import inspect
import linecache
import math
import ntpath
import operator
import os
import sysconfig
import textwrap
import types
import weakref

import numpy as np

from .emit import TWO_KINDS, Array, Callee, Chosen, Record, Scalar, Table, Unsupported, kinds_of, of_two_kinds

_RUNTIME = (Scalar, Array, Table, Record, Callee, Chosen)


def runtime(value):
    return isinstance(value, _RUNTIME)


def python_method(value, name):
    """The Python function behind ``type(value).name``, or None if it is built in."""
    for klass in type(value).__mro__:
        if name in klass.__dict__:
            attribute = klass.__dict__[name]
            return attribute if isinstance(attribute, types.FunctionType) else None
    return None


def contains_runtime(value, depth=0):
    if runtime(value):
        return True
    if depth < 4 and isinstance(value, (list, tuple)):
        return any(contains_runtime(item, depth + 1) for item in value)
    if depth < 4 and isinstance(value, dict):
        return any(contains_runtime(item, depth + 1) for item in value.values())
    return False


def _broke(node):
    return f"broke {id(node)}"


# The code of a function is read once, statement after statement, and where a value of the
# solve decides which way it goes, both ways are read. A list that the function made is
# one object while it is read: an item appended on one way would be there on the other way
# too. So each stretch of code that may or may not run, or may run more than once, is a
# region with a number of its own, and a list or a dictionary may be changed only in the
# region it was made in.
_regions = [0]
_region_numbers = itertools.count(1)


def enter_region():
    """What is read from here may or may not run: the side of a test, or the body of a loop kept as a loop."""
    _regions.append(next(_region_numbers))


def leave_region():
    _regions.pop()


def fork_region():
    """A way has left the code that is read from here and joins it again later, as after ``if ...: continue``."""
    _regions[-1] = next(_region_numbers)


def changeable(container):
    """Whether a list or a dictionary the function made may be changed here; see ``_regions``."""
    return getattr(container, "born", None) == _regions[-1]


def change(container):
    """Refuse a change of ``container`` in another region than the one it was made in."""
    if not changeable(container):
        raise Unsupported("changing a list or a dictionary on one side of a test on a value of the solve, "
                          "or in a loop, that was made before it")


class LocalList(list):
    """A list created inside compiled code; it may be changed in the region it was made in."""

    def __init__(self, *items):
        super().__init__(*items)
        self.born = _regions[-1]


class LocalDict(dict):
    """A dictionary created inside compiled code."""

    def __init__(self, *items, **named):
        super().__init__(*items, **named)
        self.born = _regions[-1]


class LocalView(LocalList):
    """What ``keys()``, ``values()`` or ``items()`` of a dictionary the function made gave, laid out.

    Python's view shows what is put into the dictionary afterwards, and this list does
    not: once the dictionary holds something else, what goes through the list is
    left to Python.
    """

    def __init__(self, owner, name):
        super().__init__(getattr(dict, name)(owner))
        self.owner, self.name = owner, name

    def _fresh(self):
        now = list(getattr(dict, self.name)(self.owner))
        mine = list(list.__iter__(self))
        same = len(now) == len(mine) and all(
            a is b or (self.name == "items" and a[0] is b[0] and a[1] is b[1]) for a, b in zip(now, mine))
        if not same:
            raise Unsupported(f"{self.name}() of a dictionary that was changed after they were taken")

    def __iter__(self):
        self._fresh()
        return list.__iter__(self)

    def __len__(self):
        self._fresh()
        return list.__len__(self)

    def __getitem__(self, index):
        self._fresh()
        return list.__getitem__(self, index)

    def __contains__(self, item):
        self._fresh()
        return list.__contains__(self, item)

    def __reversed__(self):
        self._fresh()
        return list.__reversed__(self)


class LocalOnce:
    """What ``zip``, ``enumerate``, ``map``, ``filter``, ``reversed`` or a generator expression gives.

    Python works its items out as they are asked for, and gives each of them once.
    ``make`` gives them here in the same way, one after the other as they are asked
    for, from when they are first gone through, in the stretch of code the object
    was made in. A second time through, which in Python finds nothing left, or what
    a loop that was left did not take, is left to Python.
    """

    __slots__ = ("make", "born", "used")

    def __init__(self, make):
        self.make = make
        self.born = _regions[-1]
        self.used = False

    def take(self):
        """The items, once."""
        if self.used:
            raise Unsupported("going a second time through what zip, map, a generator or the like gave")
        if self.born != _regions[-1]:
            raise Unsupported("going through what zip, map, a generator or the like gave on one side of a test "
                              "on a value of the solve, or in a loop, that was made before it")
        self.used = True
        return iter(self.make())

    def __iter__(self):
        return self.take()


class Unbound:
    """A name bound on only some paths, or to values that cannot be merged."""

    def __init__(self, name, reason="unbound"):
        self.name = name
        self.reason = reason


class Super:
    """What ``super()`` gives inside a method: ``instance`` seen from the classes after ``start``."""

    def __init__(self, start, instance):
        self.start = start
        self.instance = instance


class Opaque:
    """A value only good for an error message: a text made from numbers that are known when the code runs.

    Anything else done with it is not compiled.
    """

    def _used(self, *arguments, **named):
        raise Unsupported("a text made from values of the solve is used for more than a message")

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __hash__ = __bool__ = __len__ = __iter__ = _used
    __contains__ = __getitem__ = __add__ = __radd__ = __mod__ = __mul__ = __call__ = _used


OPAQUE = Opaque()


# ---- Source of functions --------------------------------------------------------

_trees = {}
_modules = {}
_indexes = {}
# Function -> the class whose name Python puts in front of its private names, or "".
_private = weakref.WeakKeyDictionary()
# Files whose lines were asked for since the last solve ended, and the code each compiles to.
_fresh = set()
_codes = {}


def _lines(filename):
    """The lines of a source file as it is on disk now.

    Python keeps the lines it has read. A file that was edited since, and loaded
    again as a notebook or ``importlib.reload`` does, would be read as it was.
    """
    if filename not in _fresh:
        _fresh.add(filename)
        linecache.checkcache(filename)
        _modules.pop(filename, None)
        _indexes.pop(filename, None)
        _codes.pop(filename, None)
        _imports.pop(filename, None)
    return linecache.getlines(filename)


def _module_tree(filename):
    """The parsed source file, cached; None if there is no source."""
    if filename in _modules:
        return _modules[filename]
    lines = _lines(filename)
    tree = None
    if lines:
        try:
            tree = ast.parse("".join(lines))
        except SyntaxError:
            tree = None
    _modules[filename] = tree
    return tree


def _module_index(filename):
    """(defs by (name, first line), lambdas by line) of a source file, from one walk; None without source."""
    if filename in _indexes:
        return _indexes[filename]
    module = _module_tree(filename)
    index = None
    if module is not None:
        functions, lambdas = {}, {}
        for node in ast.walk(module):
            if isinstance(node, ast.Lambda):
                lambdas.setdefault(node.lineno, []).append(node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # A decorated function starts at its first decorator.
                first = min([node.lineno] + [d.lineno for d in node.decorator_list])
                for line in {first, node.lineno}:
                    functions.setdefault((node.name, line), []).append(node)
        index = (functions, lambdas)
    _indexes[filename] = index
    return index


# Statements with names of their own, which a loop around them does not assign.
_OWN_NAMES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef,
              ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def _names_of(node):
    """The names ``node`` assigns anywhere within it, functions and classes written there aside."""
    names = set()
    pending = [node]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                names.add(node.id)
        elif not isinstance(node, _OWN_NAMES):
            pending.extend(ast.iter_child_nodes(node))
    return names


def _assigned(loop):
    """The names the statements of ``loop`` may have assigned when a pass comes round to the next one.

    What is assigned only on the way out of the loop, ahead of a ``break``, a ``return``
    or a ``raise``, is not carried from one pass to the next. Without the names of its ``else``.
    """
    round_again = set()

    def walk(statements, assigned):
        """The names assigned where ``statements`` are left at their end; None where they never are."""
        assigned = set(assigned)
        for statement in statements:
            if isinstance(statement, (ast.Break, ast.Return, ast.Raise)):
                return None
            if isinstance(statement, ast.Continue):
                round_again.update(assigned)
                return None
            if isinstance(statement, ast.If):
                assigned |= _names_of(statement.test)
                ends = [end for end in (walk(statement.body, assigned), walk(statement.orelse, assigned))
                        if end is not None]
                if not ends:
                    return None
                assigned = set().union(*ends)
            elif isinstance(statement, (ast.With, ast.AsyncWith)):
                for item in statement.items:
                    assigned |= _names_of(item)
                assigned = walk(statement.body, assigned)
                if assigned is None:
                    return None
            elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
                # A ``break`` or a ``continue`` in there is the inner loop's own.
                assigned |= _names_of(statement)
            elif isinstance(statement, ast.stmt) and any(
                    isinstance(node, (ast.Break, ast.Continue)) for node in ast.walk(statement)):
                # A statement of another kind that can leave or go round: taken to do either.
                assigned |= _names_of(statement)
                round_again.update(assigned)
            else:
                assigned |= _names_of(statement)
        return assigned

    end = walk(loop.body, ())
    if end is not None:
        round_again.update(end)
    return round_again | _names_of(loop.target if isinstance(loop, ast.For) else loop.test)


def _known_int(value):
    """The integer a loop bound is known to be when the code is read, or None."""
    if isinstance(value, Scalar):
        constant = getattr(value.value, "constant", None)
        return constant if value.kind == "i" and type(constant) is int else None
    if type(value) is int:
        return value
    return None


def forget_sources():
    """Let go of the parsed source files; the functions that were read stay.

    A parsed file is tens of thousands of objects, of which the functions a model
    uses are a small part. Kept for good, they make every later pass of Python's
    garbage collector longer. A model that is read again finds its functions; a
    file is parsed again when another of its functions is wanted.
    """
    _modules.clear()
    _indexes.clear()
    _fresh.clear()
    _codes.clear()
    _imports.clear()


# ---- The text that is read is the code that runs -------------------------------------------

# Flags of a code object that say where it was compiled, not what it does: what
# ``from __future__ import ...`` leaves in all code of a module, and the mark of a function
# written inside a class.
_PLACE = 0x8000000
for _name in __future__.all_feature_names:
    _PLACE |= getattr(__future__, _name).compiler_flag
del _name

# Where FullFlow and installed packages lie: their files do not change while a program runs.
_INSTALLED = tuple(sorted({os.path.normcase(os.path.realpath(path)) + os.sep for path in (
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    *(sysconfig.get_paths().get(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")),
) if path}))
_installed = {}


def _is_installed(filename):
    found = _installed.get(filename)
    if found is None:
        try:
            path = os.path.normcase(os.path.realpath(filename))
        except (OSError, ValueError):
            path = filename
        found = _installed[filename] = path.startswith(_INSTALLED)
    return found


def _same_code(a, b):
    """Whether two code objects are the same program, wherever in a file each was compiled."""
    if (a.co_code != b.co_code or a.co_names != b.co_names or a.co_varnames != b.co_varnames
            or a.co_freevars != b.co_freevars or a.co_cellvars != b.co_cellvars
            or a.co_argcount != b.co_argcount or a.co_posonlyargcount != b.co_posonlyargcount
            or a.co_kwonlyargcount != b.co_kwonlyargcount
            or (a.co_flags | _PLACE) != (b.co_flags | _PLACE)
            or a.co_exceptiontable != b.co_exceptiontable or len(a.co_consts) != len(b.co_consts)):
        return False
    for x, y in zip(a.co_consts, b.co_consts):
        if isinstance(x, types.CodeType):
            if not isinstance(y, types.CodeType) or not _same_code(x, y):
                return False
        elif type(x) is not type(y) or repr(x) != repr(y):
            return False
    return True


def _inner_codes(code, found):
    for item in code.co_consts:
        if isinstance(item, types.CodeType):
            found.setdefault((item.co_name, item.co_firstlineno), []).append(item)
            _inner_codes(item, found)
    return found


def _file_codes(filename):
    """The code of every function in a source file as it is now, by (name, first line); None if it does not compile."""
    if filename not in _codes:
        found = None
        lines = _lines(filename)
        if lines:
            try:
                found = _inner_codes(compile("".join(lines), filename, "exec", dont_inherit=True), {})
            except (SyntaxError, ValueError):
                found = None
        _codes[filename] = found
    return _codes[filename]


_imports = {}


def _file_imports(filename):
    """The import statements of a source file, parsed; None where they cannot be told from its lines.

    Python compiles a call such as ``np.sqrt(x)`` in another way where ``np`` is a
    name the file imports. A function compiled by itself gives the code it has in
    its file only next to the file's imports.
    """
    if filename in _imports:
        return _imports[filename]
    found, pending, depth = [], None, 0
    for line in _lines(filename):
        text = line.strip()
        if pending is None:
            if not (text.startswith("import ") or (text.startswith("from ") and " import " in text)):
                continue
            pending = []
        pending.append(text)
        depth += text.count("(") - text.count(")")
        if depth <= 0 and not text.endswith("\\"):
            found.append(" ".join(part.rstrip("\\") for part in pending))
            pending, depth = None, 0
    try:
        nodes = ast.parse("\n".join(found)).body if pending is None else None
    except (SyntaxError, ValueError):
        nodes = None
    if nodes is not None and not all(isinstance(node, (ast.Import, ast.ImportFrom)) for node in nodes):
        nodes = None
    _imports[filename] = nodes
    return nodes


def _is_what_runs(tree, code):
    """Whether the syntax tree found for a function is the text its code was made from.

    A file can be edited after the program loaded it. The program still runs what
    it loaded, and the text no longer says what that is. The tree is compiled by
    itself, which is quick: next to the file's import statements, as Python compiles
    a file, and without them, as a notebook compiles each statement of a cell. The
    whole file is compiled only where that does not settle it, as for a method that
    uses ``super()`` or a function inside another.
    """
    filename = code.co_filename
    if _is_installed(filename):
        return True
    name = code.co_name
    if isinstance(tree, ast.Lambda):
        statement = ast.Expr(value=tree)
        ast.copy_location(statement, tree)
    else:
        statement = tree
    for imports in (_file_imports(filename), ()):
        if imports is None:
            continue
        try:
            module = compile(ast.Module(body=list(imports) + [statement], type_ignores=[]), filename, "exec",
                             dont_inherit=True)
        except (SyntaxError, ValueError, TypeError):
            continue
        if any(isinstance(item, types.CodeType) and item.co_name == name and _same_code(item, code)
               for item in module.co_consts):
            return True
    codes = _file_codes(filename)
    if codes is None:
        return False
    for item in codes.get((name, code.co_firstlineno), ()):
        if _same_code(item, code) and (name != "<lambda>" or _is_at(item, tree)):
            return True
    return False


def _within(code, tree) -> bool:
    """Whether everything the code of a lambda does is written inside the body of the lambda ``tree``.

    The code says for each instruction where in the file it was written. Not every
    Python gives an instruction the place of the whole body, as of one that is a
    conditional expression, so the body is found by what lies inside it.
    """
    body = tree.body
    start, end = (body.lineno, body.col_offset), (body.end_lineno, body.end_col_offset)
    found = False
    for line, last, column, stop in code.co_positions():
        if None in (line, last, column, stop) or (column == 0 and stop == 0):
            # No place, or the line the lambda starts on.
            continue
        if (line, column) < start or (last, stop) > end:
            return False
        found = True
    return found


def _span(tree):
    body = tree.body
    return (body.end_lineno - body.lineno, body.end_col_offset - body.col_offset)


def _is_at(code, tree):
    """Whether ``code``, compiled from a whole file, is the lambda ``tree`` and not another one on its line."""
    if not _within(code, tree):
        return False
    # A lambda written inside this one holds less of the line: it is not this one's code if it holds it all.
    return not any(isinstance(node, ast.Lambda) and node is not tree and _within(code, node)
                   for node in ast.walk(tree))


def _own_lines(code):
    """The syntax tree of a ``def`` from its own lines of the file, or None.

    Most functions are read from files of thousands of lines, of which they are a
    few dozen. None for a lambda, and wherever the lines do not parse by themselves:
    the function is then looked up in its whole file.
    """
    if code.co_name == "<lambda>":
        return None
    lines = _lines(code.co_filename)
    first = code.co_firstlineno
    if not 1 <= first <= len(lines):
        return None
    start = lines[first - 1]
    indent = len(start) - len(start.lstrip())
    stop = first
    # A statement ends where a line that is neither blank nor a comment starts no further in.
    # Such a line inside brackets or a string would end it too soon, and nothing would parse.
    while stop < len(lines):
        line = lines[stop]
        text = line.strip()
        if text and not text.startswith("#") and len(line) - len(line.lstrip()) <= indent:
            if not (text.startswith("def ") or text.startswith("async def ") or text.startswith("@")) \
                    or not lines[stop - 1].strip().startswith("@"):
                break
        stop += 1
    source = "".join(lines[first - 1:stop])
    try:
        # Inside ``if 1:`` an indented statement parses with its columns as they are.
        tree = ast.parse("if 1:\n" + source if indent else source)
    except (SyntaxError, ValueError):
        return None
    body = tree.body[0].body if indent else tree.body
    if len(body) != 1 or not isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) \
            or body[0].name != code.co_name:
        return None
    node = body[0]
    ast.increment_lineno(node, first - 2 if indent else first - 1)
    return node


def function_tree(function):
    """The syntax tree of ``function`` (a def or lambda), cached per code object."""
    code = function.__code__
    cached = _trees.get(code)
    if cached is not None:
        return cached
    tree = _own_lines(code)
    if tree is not None:
        if isinstance(tree, ast.AsyncFunctionDef):
            raise Unsupported("async function")
        if not _is_what_runs(tree, code):
            raise Unsupported(f"the source file of {code.co_name} was changed after the program loaded it")
        _trees[code] = tree
        return tree
    index = _module_index(code.co_filename)
    if index is None:
        raise Unsupported(f"no source for {code.co_name}")
    functions, lambdas = index
    if code.co_name == "<lambda>":
        # The lambda of that line whose body holds all the code does, and the innermost such one.
        found = sorted((node for node in lambdas.get(code.co_firstlineno, ()) if _within(code, node)), key=_span)[:1]
    else:
        found = functions.get((code.co_name, code.co_firstlineno), ())
    if len(found) != 1:
        raise Unsupported(f"cannot locate the source of {code.co_qualname}")
    tree = found[0]
    if isinstance(tree, ast.AsyncFunctionDef):
        raise Unsupported("async function")
    if not _is_what_runs(tree, code):
        raise Unsupported(f"the source file of {code.co_name} was changed after the program loaded it")
    _trees[code] = tree
    return tree


# ---- Environments ----------------------------------------------------------------

class Frame:
    """One function invocation."""

    def __init__(self, function, names, globals_, closure):
        self.function = function
        self.names = names
        self.globals = globals_
        self.closure = closure
        self.returns = []      # (position, value)
        self.loops = []        # stack of LoopTarget
        self.outer = None      # of a comprehension: the frame of the function around it


def _holds(value, array, depth=0):
    """Whether ``value`` is ``array`` or a local container holding it."""
    if value is array:
        return True
    if depth < 4 and isinstance(value, (list, tuple, LocalList)):
        return any(_holds(item, array, depth + 1) for item in value)
    if depth < 4 and isinstance(value, (dict, LocalDict)):
        return any(_holds(item, array, depth + 1) for item in value.values())
    return False


class LoopTarget:
    def __init__(self):
        self.breaks = []       # (position, names)
        self.continues = []


class Exit(Exception):
    """All paths left the current statement list (return, break, continue or raise)."""


class Raised(Exception):
    """A ``raise`` statement that Python gets to whenever it gets to the ``try`` around it.

    ``kind`` is the class of what it raises. The ``try`` whose handler takes that class reads
    the handler, as for an error that reading the code raised itself.
    """

    def __init__(self, kind):
        super().__init__(kind.__name__)
        self.kind = kind


_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.MatMult: operator.matmul, ast.BitAnd: operator.and_, ast.BitOr: operator.or_,
    ast.BitXor: operator.xor, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
}
_COMPARE = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Is: operator.is_, ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
}
_COMPARE_LLVM = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}

# Runtime loops are unrolled when they run this many times or fewer.
UNROLL_LOOPS = 8
# Loops that must be unrolled may run at most this many times.
MAX_UNROLL = 512
# The solver's own functions go through the parts of a model, however many there are.
_OWN = ("fullflow.Engine.", "fullflow.Solvers.")


def most(frame):
    """How many times a loop of the function that ``frame`` reads may be written out."""
    if (getattr(frame.function, "__module__", None) or "").startswith(_OWN):
        return math.inf
    return MAX_UNROLL


def conditional(error):
    """What to raise for ``error``, which reading code raised that may or may not run.

    Reading works with the values that are known, and what it raises is what Python
    raises when it gets to that code. Python may never get there, so no ``try`` around
    it may take the error as raised: the code is not compiled.
    """
    if isinstance(error, (Unsupported, Exit)):
        return error
    found = Unsupported(f"{type(error).__name__} in code that a value of the solve may leave out: {error}")
    where = getattr(error, "where", None)
    if where is not None:
        found.where = where
    return found


def describe(error):
    """Where compiling stopped, for the solver statistics."""
    where = getattr(error, "where", None)
    if where is None:
        return str(error)
    function, line = where
    code = function.__code__
    owner = getattr(function, "__qualname__", code.co_name)
    # The file without its folders, whichever way the system separates them.
    return f"{owner} ({ntpath.basename(code.co_filename)}, line {line}): {error}"


class Reader:
    """Evaluates functions over known and runtime values through ``self.code``."""

    def __init__(self, code, context, library):
        self.code = code            # the emitter
        self.context = context      # knows States, components and slots
        self.library = library      # handlers for builtins, math and NumPy
        self.depth = 0
        self.frames = []
        self.merging = 0               # unrolled loops open, whose paths are joined later
        self.named = 0                 # names given with := so far
        self._tries = []               # the ``try`` statements being read: [statement, frame, where its body is]
        # When set, a branch taken at runtime that cannot be compiled returns to
        # Python instead; each such branch is listed here.
        self.python_branches = None
        # Boolean masks of the masked assignment being read.
        self.masks = ()
        # Set while the step code is read for every model: it makes functions of their own of
        # the ones that code names; see ``kernel``.
        self.kernel = None

    # ---- Calls ---------------------------------------------------------------------
    def call(self, function, args, kwargs=None):
        kwargs = kwargs or {}
        if isinstance(function, Chosen):
            return self.each(function, lambda option: self.call(option, args, kwargs))
        if not self._read_from_its_code(function):
            # Python's own functions, and the ones the compiler has code for, take a value that is
            # there: each option of one that is chosen as the code runs, in turn.
            for place, value in enumerate(args):
                if isinstance(value, Chosen):
                    return self.each(value, lambda option: self.call(
                        function, list(args[:place]) + [option] + list(args[place + 1:]), kwargs))
            for name, value in kwargs.items():
                if isinstance(value, Chosen):
                    return self.each(value, lambda option: self.call(function, args, {**kwargs, name: option}))
        known = self.library.known_result(function, args, kwargs)
        if known is not NotImplemented:
            return known
        handler = self.library.handler(function)
        if handler is not None:
            return handler(self, args, kwargs)
        if isinstance(function, types.BuiltinMethodType) and isinstance(
                getattr(function, "__self__", None), (LocalList, LocalDict)):
            result = self.library.known_method(self, function.__self__, function.__name__, args, kwargs)
            if result is not NotImplemented:
                return result
        if isinstance(function, types.MethodType):
            if function.__name__ == "evaluate_states" and not args and not kwargs:
                driver = self.library.component_drivers.get(id(function.__self__))
                if driver is not None:
                    return self.call(driver[0], list(driver[1]))
            return self.call(function.__func__, [function.__self__] + list(args), kwargs)
        if isinstance(function, types.FunctionType):
            return self.inline(function, args, kwargs)
        if isinstance(function, (staticmethod, classmethod)):
            raise Unsupported("descriptor call")
        if isinstance(function, type):
            return self.library.construct(self, function, args, kwargs)
        if isinstance(function, functools.partial):
            # Read through to the function it stands for, with the arguments it holds: each is
            # read as an attribute, so that a change of it is seen.
            named = dict(self.attribute(function, "keywords"))
            named.update(kwargs)
            return self.call(self.attribute(function, "func"), list(self.attribute(function, "args")) + list(args),
                             named)
        call = getattr(type(function), "__call__", None)
        if isinstance(call, types.FunctionType):
            found = getattr(self.context, "found", None)
            if found is not None:
                # The class can be given another way to be called.
                found(type(function), "__call__", call)
            return self.inline(call, [function] + list(args), kwargs)
        if not any(contains_runtime(a) for a in args) and not any(contains_runtime(v) for v in kwargs.values()):
            return self.library.known_call(self, function, args, kwargs)
        raise Unsupported(f"call of {getattr(function, '__name__', function)!r}")

    def _read_from_its_code(self, function) -> bool:
        """Whether a call of ``function`` is read from the code it was written as, where a name can
        stand for a value that is chosen as the code runs."""
        if isinstance(function, types.MethodType):
            function = function.__func__
        if isinstance(function, functools.partial):
            return self._read_from_its_code(function.func)
        if isinstance(function, type):
            return False
        try:
            if self.library.handler(function) is not None:
                return False
        except Exception:  # noqa: BLE001 - a callable that cannot be looked up has no code of the compiler's
            pass
        return isinstance(function, types.FunctionType) or isinstance(
            getattr(type(function), "__call__", None), types.FunctionType)

    def each(self, chosen, read):
        """What ``read(option)`` gives for the option that ``chosen`` stands for where the code runs.

        The code takes a way of its own for each option, on which the option is the known
        value it is, and the ways are joined as the sides of a test are: numbers into a
        number of the solve, texts that differ into a value that is chosen again.
        """
        code, options = self.code, chosen.options
        paths = []
        named = self.named
        failed = None
        for place, option in enumerate(options):
            others = None
            if place + 1 < len(options):
                here, others = code.branch(code.compare("==", chosen.which, code.constant(place)))
                code.goto(here)
            self.context.enter_branch(chosen.which)
            enter_region()
            marks = None
            if self.python_branches is not None:
                marks = code.mark(), self.context.mark()
            try:
                value = read(option)
                self._named_on_one_way(named)
                paths.append((code.position(), {"value": value}))
            except Exit:
                # This option raises whatever else it is given: the others are all that go on.
                failed = Exit()
            except Exception as error:
                # What cannot be done with this option, or what Python raises for it: Python's,
                # where the code runs into it. A test before it may have left this option out.
                if marks is None or isinstance(error, NeedsUnroll):
                    raise conditional(error) from None
                code.reset(marks[0])
                self.context.reset(marks[1])
                code.fail_now("python")
                failed = conditional(error)
                self.python_branches.append(describe(error))
            finally:
                leave_region()
                self.context.leave_branch()
            if others is not None:
                code.goto(others)
        if not paths:
            raise failed
        merged = code.merge(paths, self)["value"]
        if isinstance(merged, Unbound):
            raise Unsupported(f"what is done with a value that is one of several gives values that cannot be merged "
                              f"({merged.reason})")
        return merged

    def inline(self, function, args, kwargs):
        if self.kernel is not None and self.kernel.takes(function):
            return self.kernel.call(self, function, args, kwargs)
        return self.read(function, args, kwargs)

    def read(self, function, args, kwargs):
        """What ``function`` gives for these values, with its code written where the reader is."""
        if self.depth > 400:
            raise Unsupported("recursion")
        made = self.library.made_formula(self, function, args, kwargs)
        if made is not self.library.unmade:
            return made
        tree = function_tree(function)
        self.context.guard_code(function)
        names = self.bind(function, tree.args, list(args), dict(kwargs))
        closure = {}
        if function.__closure__:
            for name, cell in zip(function.__code__.co_freevars, function.__closure__):
                try:
                    closure[name] = cell.cell_contents
                except ValueError:
                    raise Unsupported(f"empty closure cell {name}") from None
                self.context.guard_closure(cell, closure[name])
        frame = Frame(function, names, function.__globals__, closure)
        self.depth += 1
        self.frames.append(frame)
        region = _regions[-1]
        # The statement that makes this call: what follows the call in it is read at its line again.
        calling = self.context.node
        try:
            if isinstance(tree, ast.Lambda):
                return self.expression(tree.body, frame)
            try:
                self.statements(tree.body, frame)
                frame.returns.append((self.code.position(), None))
            except Exit:
                pass
            if not frame.returns and len(self.frames) > 1:
                # Every path raised: what the caller does after this call is never reached.
                raise Exit
            return self.merge_returns(frame)
        except Exception as error:
            if not hasattr(error, "where"):
                node = self.context.node
                try:
                    error.where = (function, getattr(node, "lineno", None))
                except Exception:
                    pass
            if _regions[-1] != region:
                # A way left the function at a test on a value of the solve before this.
                raise conditional(error) from None
            raise
        finally:
            self.frames.pop()
            self.depth -= 1
            self.context.node = calling
            # Whatever left the function early has joined again where it returns.
            _regions[-1] = region

    def bind(self, function, arguments, args, kwargs):
        names = {}
        positional = list(arguments.posonlyargs) + list(arguments.args)
        defaults = function.__defaults__ or ()
        kwdefaults = function.__kwdefaults__ or {}
        first_default = len(positional) - len(defaults)
        for index, parameter in enumerate(positional):
            if index < len(args):
                names[parameter.arg] = args[index]
            elif parameter.arg in kwargs:
                names[parameter.arg] = kwargs.pop(parameter.arg)
            elif index >= first_default:
                names[parameter.arg] = self.context.default_value(self, function, "__defaults__", index - first_default)
            else:
                raise Unsupported(f"missing argument {parameter.arg}")
        extra = args[len(positional):]
        if arguments.vararg is not None:
            names[arguments.vararg.arg] = tuple(extra)
        elif extra:
            raise Unsupported("too many arguments")
        for parameter in arguments.kwonlyargs:
            if parameter.arg in kwargs:
                names[parameter.arg] = kwargs.pop(parameter.arg)
            elif parameter.arg in kwdefaults:
                names[parameter.arg] = self.context.default_value(self, function, "__kwdefaults__", parameter.arg)
            else:
                raise Unsupported(f"missing argument {parameter.arg}")
        if arguments.kwarg is not None:
            names[arguments.kwarg.arg] = LocalDict(kwargs)
        elif kwargs:
            raise Unsupported(f"unexpected arguments {sorted(kwargs)}")
        return names

    def merge_returns(self, frame):
        returns = frame.returns
        if not returns:
            # Every path raised.
            return None
        if len(returns) == 1:
            position, value = returns[0]
            self.code.goto(position)
            return value
        names = self.code.merge([(position, {"value": value}) for position, value in returns], self)
        value = names["value"]
        if isinstance(value, Unbound):
            raise Unsupported(f"return values cannot be merged ({value.reason})")
        return value

    # ---- Statements -----------------------------------------------------------------
    def statements(self, body, frame):
        for node in body:
            self.statement(node, frame)

    def statement(self, node, frame):
        method = getattr(self, "s_" + type(node).__name__, None)
        if method is None:
            raise Unsupported(f"statement {type(node).__name__}")
        self.context.at(node)
        method(node, frame)

    def s_Expr(self, node, frame):
        value = node.value
        if isinstance(value, ast.Constant):
            return
        self.expression(value, frame)

    def s_Pass(self, node, frame):
        pass

    def s_Assign(self, node, frame):
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Subscript):
            target = node.targets[0]
            # Python works the index out once, after the value. Where working it out does
            # nothing else, it is looked at first: a mask of truth values decides how the
            # value is read.
            if not isinstance(target.slice, (ast.Slice, ast.Tuple)) and self._only_reads(target.slice, frame):
                mask = self.index_expression(target.slice, frame)
                if isinstance(mask, Array) and mask.dtype == "b":
                    self.masked_assign(target, mask, node.value, frame)
                    return
        value = self.expression(node.value, frame)
        for target in node.targets:
            self.assign(target, value, frame)

    def _only_reads(self, node, frame):
        """Whether working out the expression ``node`` does nothing but give its value.

        Names, attributes, numbers, arithmetic, comparisons and calls of NumPy's functions
        count. Any other call may change something, as ``order.pop()`` does.
        """
        for part in ast.walk(node):
            if isinstance(part, (ast.NamedExpr, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                                 ast.GeneratorExp, ast.Await, ast.Yield, ast.YieldFrom)):
                return False
            if isinstance(part, ast.Call):
                function = part.func
                while isinstance(function, ast.Attribute):
                    function = function.value
                if not isinstance(function, ast.Name):
                    return False
                try:
                    called = self.expression(part.func, frame)
                except Exception:
                    return False
                module = getattr(called, "__module__", None) or ""
                if not (isinstance(called, np.ufunc) or module == "numpy" or module.startswith("numpy.")
                        or called in (abs, len, min, max, float, int, bool)):
                    return False
        return True

    def masked_assign(self, target, mask, value_node, frame):
        """``out[mask] = f(z[mask], ...)``: ``f`` of whole arrays, kept where ``mask`` holds.

        Every runtime mask in the value must be ``mask`` itself, so the value
        is element by element in the masked arrays.
        """
        owner = self.expression(target.value, frame)
        if np.shape(owner) != mask.shape or not isinstance(owner, (Array, np.ndarray)):
            raise Unsupported("boolean mask of another shape")
        names = [] if isinstance(owner, Array) else self.own_array(target.value, owner, frame)
        saved = self.masks
        self.masks = (mask,)
        try:
            value = self.expression(value_node, frame)
        finally:
            self.masks = saved
        merged = self.library.np_where(self, [mask, value, owner], {})
        if isinstance(owner, Array):
            self.library.setitem(self, owner, Ellipsis, merged)
        else:
            # A local array of fixed values becomes the runtime result.
            for name in names:
                frame.names[name] = merged

    def s_AnnAssign(self, node, frame):
        if node.value is not None:
            self.assign(node.target, self.expression(node.value, frame), frame)

    def _in_place(self, op, current, value_node, frame):
        """``current op= value`` where the class of ``current`` writes that operator itself: (True, what it gives).

        Python calls ``__iadd__`` and the like where a class has one, and gives the name what it
        returns; ``__add__`` only where it has none or that one declines.
        """
        if runtime(current) or isinstance(current, (Unbound, LocalList, LocalDict)):
            return False, None
        function = python_method(current, _IN_PLACE[op])
        if function is None:
            return False, None
        value = self.expression(value_node, frame)
        result = self.inline(function, [current, value], {})
        if result is NotImplemented:
            return True, self.binary(op, current, value)
        return True, result

    def s_AugAssign(self, node, frame):
        target = node.target
        op = type(node.op)
        if isinstance(target, ast.Name):
            current = self.name(target.id, frame)
            done, result = self._in_place(op, current, node.value, frame)
            if done:
                self.assign(target, result, frame)
                return
            if isinstance(current, Array):
                # NumPy arrays change in place.
                result = self.binary(op, current, self.expression(node.value, frame), inplace=True)
                self.library.assign_into(self, current, result)
                return
            if isinstance(current, LocalList) and op is ast.Add:
                items = self.iterate(self.expression(node.value, frame))
                change(current)
                current.extend(items)
                return
            if isinstance(current, LocalList) and op is ast.Mult:
                times = self.expression(node.value, frame)
                if runtime(times) or type(times) is not int:
                    raise Unsupported("a list made longer by a number that is not a known whole number")
                change(current)
                current[:] = list(list.__iter__(current)) * times
                return
            if isinstance(current, LocalDict) and op is ast.BitOr:
                other = self.expression(node.value, frame)
                if not isinstance(other, (dict, LocalDict)):
                    raise Unsupported("a dictionary joined with something that is not a dictionary")
                change(current)
                current.update(other)
                return
            if isinstance(current, _CHANGED_IN_PLACE):
                # Python changes the object itself, which other names may hold too: a new object
                # under this name alone would not be that.
                raise Unsupported(f"changing a {type(current).__name__} with an operator that changes it in place")
            if isinstance(current, np.ndarray):
                # NumPy changes the array in place: only an array no one else holds can be replaced.
                names = self.own_array(target, current, frame)
                result = self.binary(op, current, self.expression(node.value, frame))
                for name in names:
                    frame.names[name] = result
                return
            self.assign(target, self.binary(op, current, self.expression(node.value, frame)), frame)
            return
        if isinstance(target, ast.Attribute):
            owner = self.expression(target.value, frame)
            current = self.attribute(owner, self.private(target.attr, frame))
            done, result = self._in_place(op, current, node.value, frame)
            if done:
                self.set_attribute(owner, self.private(target.attr, frame), result)
                return
            value = self.binary(op, current, self.expression(node.value, frame), inplace=isinstance(current, Array))
            if isinstance(current, Array) and not current.readonly and self.context.is_view(owner, self.private(target.attr, frame)) is False:
                self.library.assign_into(self, current, value)
                return
            self.set_attribute(owner, self.private(target.attr, frame), value)
            return
        if isinstance(target, ast.Subscript):
            owner = self.writable(target.value, self.expression(target.value, frame), frame)
            index = self.index_expression(target.slice, frame)
            current = self.library.getitem(self, owner, index)
            done, result = self._in_place(op, current, node.value, frame)
            if not done:
                result = self.binary(op, current, self.expression(node.value, frame))
            self.library.setitem(self, owner, index, result)
            return
        raise Unsupported("augmented assignment target")

    def assign(self, target, value, frame):
        if isinstance(target, ast.Name):
            frame.names[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            starred = [i for i, item in enumerate(target.elts) if isinstance(item, ast.Starred)]
            items = self.iterate(value)
            if starred:
                s = starred[0]
                after = len(target.elts) - s - 1
                if len(items) < len(target.elts) - 1:
                    raise Unsupported("unpacking count")
                head, middle, tail = items[:s], items[s:len(items) - after], items[len(items) - after:]
                for t, v in zip(target.elts[:s], head):
                    self.assign(t, v, frame)
                self.assign(target.elts[s].value, LocalList(middle), frame)
                for t, v in zip(target.elts[s + 1:], tail):
                    self.assign(t, v, frame)
            else:
                if len(items) != len(target.elts):
                    raise Unsupported("unpacking count")
                for t, v in zip(target.elts, items):
                    self.assign(t, v, frame)
        elif isinstance(target, ast.Attribute):
            self.set_attribute(self.expression(target.value, frame), self.private(target.attr, frame), value)
        elif isinstance(target, ast.Subscript):
            owner = self.writable(target.value, self.expression(target.value, frame), frame)
            index = self.index_expression(target.slice, frame)
            self.library.setitem(self, owner, index, value)
        elif isinstance(target, ast.Starred):
            raise Unsupported("starred assignment")
        else:
            raise Unsupported(f"assignment to {type(target).__name__}")

    def names(self, array) -> bool:
        """Whether a name of a function being read stands for ``array``, or for a list that holds it."""
        return any(_holds(value, array) for frame in self.frames for value in frame.names.values())

    def own_array(self, node, array, frame):
        """Names in this frame bound to ``array``, which the code made and nothing else holds; else Unsupported."""
        if not isinstance(node, ast.Name) or not self.library.is_fresh(array):
            raise Unsupported("changing an array the model holds")
        if self.context.was_given(array):
            # Python's State holds this very array: what is written into it now is the State's too.
            raise Unsupported("changing an array after it was given to a State or kept as an attribute")
        # The innermost call is this one: loops read its body in copies of its names.
        for other in self.frames[:-1]:
            if any(_holds(value, array) for value in other.names.values()):
                raise Unsupported("changing an array that is also held elsewhere")
        if any(value is not array and _holds(value, array) for value in frame.names.values()):
            raise Unsupported("changing an array that is also held elsewhere")
        names = [name for name, value in frame.names.items() if value is array]
        if len(names) > 1 and (frame is not self.frames[-1] or self.merging):
            # Paths are joined name by name, which would part the two names.
            raise Unsupported("changing an array with two names inside a branch or loop")
        return names

    def writable(self, node, owner, frame):
        """A fixed array the code made becomes a runtime array before an element is written."""
        if not isinstance(owner, np.ndarray) or not isinstance(node, ast.Name) or not self.library.is_fresh(owner):
            return owner
        names = self.own_array(node, owner, frame)
        result = self.library.runtime_copy(self, owner)
        for name in names:
            frame.names[name] = result
        return result

    def s_Return(self, node, frame):
        value = None if node.value is None else self.expression(node.value, frame)
        frame.returns.append((self.code.position(), value))
        raise Exit

    def s_Raise(self, node, frame):
        kind = self._raised_kind(node, frame)
        if kind is not None:
            # Python gets to this statement at every evaluation that gets to the ``try`` around it,
            # where no way has left since that ``try`` began the statement it is at: its handler
            # for this error is what follows, and nothing ends the evaluation.
            for entry in reversed(self._tries):
                tried, around, before = entry
                if before != (_regions[-1], len(_regions), self._joins(around)):
                    break
                if self._handler_for(tried, around, kind) is not None:
                    raise Raised(kind)
                if tried.finalbody:
                    break
        # The message is formed in Python when the point is evaluated again there.
        self.code.raise_error()
        raise Exit

    def _raised_kind(self, node, frame):
        """The class of the error a ``raise`` statement raises, where reading it tells; else None."""
        raised = node.exc
        if raised is None:
            return None
        if isinstance(raised, ast.Call):
            raised = raised.func
        if not isinstance(raised, (ast.Name, ast.Attribute)):
            return None
        try:
            kind = self.expression(raised, frame)
        except Exception:
            return None
        if isinstance(kind, type) and issubclass(kind, BaseException):
            return kind
        if isinstance(kind, BaseException):
            return type(kind)
        return None

    def _handler_for(self, node, frame, kind):
        """The handler of the ``try`` statement ``node`` that takes an error of the class ``kind``; None when none does."""
        for handler in node.handlers:
            taken = Exception if handler.type is None else self.expression(handler.type, frame)
            if not isinstance(taken, tuple):
                taken = (taken,)
            if not all(isinstance(each, type) and issubclass(each, BaseException) for each in taken):
                return None
            if issubclass(kind, taken):
                return handler
        return None

    def s_Assert(self, node, frame):
        test = self.boolean(self.expression(node.test, frame))
        if not runtime(test):
            if not test:
                self.code.raise_error()
                raise Exit
            return
        self.code.fail(self.code.builder.not_(self.truth(test)), "error")

    def s_Delete(self, node, frame):
        for target in node.targets:
            if isinstance(target, ast.Name):
                frame.names.pop(target.id, None)
            else:
                raise Unsupported("del")

    def s_Global(self, node, frame):
        raise Unsupported("global statement")

    s_Nonlocal = s_Global

    def s_Import(self, node, frame):
        for alias in node.names:
            module = __import__(alias.name)
            if alias.asname:
                for part in alias.name.split(".")[1:]:
                    module = getattr(module, part)
                frame.names[alias.asname] = module
            else:
                frame.names[alias.name.split(".")[0]] = module

    def s_ImportFrom(self, node, frame):
        if node.level:
            raise Unsupported("relative import")
        module = __import__(node.module, fromlist=[a.name for a in node.names])
        for alias in node.names:
            frame.names[alias.asname or alias.name] = getattr(module, alias.name)

    def s_With(self, node, frame):
        for item in node.items:
            manager = self.expression(item.context_expr, frame)
            if not self.library.harmless_context(manager):
                raise Unsupported("with statement")
            if item.optional_vars is not None:
                raise Unsupported("with ... as")
        self.statements(node.body, frame)

    def s_FunctionDef(self, node, frame):
        raise Unsupported("nested function definition")

    def s_ClassDef(self, node, frame):
        raise Unsupported("class definition")

    @staticmethod
    def _joins(frame):
        """How many returns, and how many breaks and continues of each loop, were read so far."""
        return len(frame.returns), [(len(loop.breaks), len(loop.continues)) for loop in frame.loops]

    @staticmethod
    def _drop_joins(frame, joins):
        """Forget the returns, breaks and continues read since ``joins``: they lie in discarded code."""
        returns, loops = joins
        del frame.returns[returns:]
        for loop, (breaks, continues) in zip(frame.loops, loops):
            del loop.breaks[breaks:]
            del loop.continues[continues:]

    def s_Try(self, node, frame):
        # Errors raised at runtime end the evaluation, and Python evaluates the
        # point again; only errors raised while compiling reach the handlers.
        before = None
        # What a ``raise`` statement on the way looks at; see ``s_Raise``.
        entry = [node, frame, None]
        self._tries.append(entry)
        try:
            try:
                for statement in node.body:
                    entry[2] = before = _regions[-1], len(_regions), self._joins(frame)
                    self.statement(statement, frame)
            finally:
                self._tries.pop()
        except (Unsupported, Exit) as stop:
            if isinstance(stop, Exit) and node.finalbody:
                raise Unsupported("leaving a try block that has finally") from None
            raise
        except Exception as error:
            if before != (_regions[-1], len(_regions), self._joins(frame)):
                # A way left the statement before it raised this: Python raises it on the others only.
                raise conditional(error) from None
            # Python raises this whenever it gets here, after everything that was read up to
            # it: that code and its names stay, and the handler follows them.
            raised = type(error) is Raised
            for handler in node.handlers:
                kind = Exception if handler.type is None else self.expression(handler.type, frame)
                if issubclass(error.kind, kind) if raised else isinstance(error, kind):
                    if handler.name:
                        # What a ``raise`` statement raised was not made while the code was read.
                        frame.names[handler.name] = OPAQUE if raised else error
                    self._before_finally(node, handler.body, frame)
                    break
            else:
                # No handler takes it: it goes on, after ``finally``.
                self.statements(node.finalbody, frame)
                raise
            self.statements(node.finalbody, frame)
            return
        self._before_finally(node, node.orelse, frame)
        self.statements(node.finalbody, frame)

    s_TryStar = s_Try

    def _before_finally(self, node, body, frame):
        """Read ``body``, a handler or the ``else`` of the ``try`` statement ``node``.

        Python runs ``finally`` on every way out of it. The way through its end is the
        caller's. An error of its own, which Python raises at every evaluation, goes on
        after ``finally``. A ``return``, a ``break`` or a ``continue`` would have to run
        ``finally`` before it leaves: such code is left to Python.
        """
        if not node.finalbody:
            self.statements(body, frame)
            return
        before = None
        try:
            for statement in body:
                before = _regions[-1], len(_regions), self._joins(frame)
                self.statement(statement, frame)
        except Exit:
            raise Unsupported("leaving a try block that has finally") from None
        except Unsupported:
            raise
        except Exception as error:
            if before != (_regions[-1], len(_regions), self._joins(frame)):
                raise conditional(error) from None
            self.statements(node.finalbody, frame)
            raise

    # ---- Branches ----------------------------------------------------------------------
    def s_If(self, node, frame):
        test = self.boolean(self.expression(node.test, frame))
        if not runtime(test):
            self.statements(node.body if self.known_truth(test) else node.orelse, frame)
            return
        condition = self.truth(test)
        paths = []
        left = False
        then_position, else_position = self.code.branch(condition)
        for position, body in ((then_position, node.body), (else_position, node.orelse)):
            self.code.goto(position)
            names = dict(frame.names)
            branch = Frame(frame.function, names, frame.globals, frame.closure)
            branch.returns, branch.loops = frame.returns, frame.loops
            self.context.enter_branch(test)
            enter_region()
            marks = None
            if self.python_branches is not None:
                marks = self.code.mark(), self.context.mark()
            joins = self._joins(frame)
            try:
                self.statements(body, branch)
                paths.append((self.code.position(), names))
            except Exit:
                # A side that returned, or went on with its loop, joins the code again later;
                # one that raised an error does not.
                left = left or joins != self._joins(frame)
            except Exception as error:
                # Code that cannot be compiled, or that raises as it is read: Python raises
                # that only where it takes this side.
                if marks is None or isinstance(error, NeedsUnroll):
                    raise conditional(error) from None
                self.code.reset(marks[0])
                self.context.reset(marks[1])
                # A return or a break that this side made before it stopped is not made by the code.
                self._drop_joins(frame, joins)
                self.code.fail_now("python")
                # The reason in words: the error itself would keep everything read so far alive.
                self.python_branches.append(describe(error))
            finally:
                leave_region()
                self.context.leave_branch()
        if not paths:
            raise Exit
        if left:
            # One side returned, or went on with its loop: it joins what is read from here later.
            fork_region()
        frame.names.clear()
        frame.names.update(self.code.merge(paths, self))

    def known_truth(self, value):
        if isinstance(value, Unbound):
            raise Unsupported(f"name {value.name} is {value.reason}")
        try:
            return bool(value)
        except Exception as error:
            raise Unsupported(f"truth of {type(value).__name__}: {error}") from None

    def truth(self, value):
        """An i1 for the truth of a runtime value."""
        if isinstance(value, Scalar):
            return self.code.truth(value)
        if isinstance(value, Array):
            if value.size != 1:
                raise Unsupported("truth of an array")
            return self.code.truth(self.code.load(value, 0))
        raise Unsupported("truth")

    # ---- Loops -------------------------------------------------------------------------
    def s_For(self, node, frame):
        iterable = self.expression(node.iter, frame)
        if type(iterable) is LocalOnce:
            # Its items are worked out as the loop asks for them: none after the loop is left.
            self.unrolled_loop(node, frame, iterable.take())
            return
        if type(iterable) in (LocalList, LocalDict):
            # Python goes through it as it is at each turn: a list that the loop makes longer
            # is gone through to its new end, and a dictionary that it changes stops the loop.
            self.unrolled_loop(node, frame, iter(iterable))
            return
        count = self.library.runtime_range(iterable)
        if count is not None:
            self.runtime_for(node, frame, *count)
            return
        items = self.iterate(iterable)
        if len(items) > most(frame):
            raise Unsupported("loop too long to unroll")
        self.unrolled_loop(node, frame, items)

    def unrolled_loop(self, node, frame, items):
        target = LoopTarget()
        frame.loops.append(target)
        exits = []
        self.merging += 1
        region, returned = _regions[-1], len(frame.returns)
        try:
            ended = True
            try:
                limit = most(frame)
                for turn, item in enumerate(items):
                    if turn >= limit:
                        raise Unsupported("loop too long to unroll")
                    self.assign(node.target, item, frame)
                    target.continues = []
                    try:
                        self.statements(node.body, frame)
                        fallthrough = [(self.code.position(), dict(frame.names))]
                    except Exit:
                        fallthrough = []
                    paths = fallthrough + target.continues
                    if not paths:
                        ended = False
                        break
                    frame.names.clear()
                    frame.names.update(self.code.merge(paths, self))
            finally:
                frame.loops.pop()
            if ended:
                # The ``else`` of the loop is outside it: a ``break`` or a ``continue`` written
                # there is of the loop around this one.
                try:
                    self.statements(node.orelse, frame)
                    exits.append((self.code.position(), dict(frame.names)))
                except Exit:
                    pass
            exits.extend(target.breaks)
        finally:
            self.merging -= 1
        if not exits:
            raise Exit
        frame.names.clear()
        frame.names.update(self.code.merge(exits, self))
        if len(frame.returns) == returned:
            # Every way that left a turn of the loop has joined again here.
            _regions[-1] = region

    def runtime_for(self, node, frame, start, stop, step, element):
        """A loop over a runtime or long range: kept as a loop in the code."""
        known = not runtime(start) and not runtime(stop) and not runtime(step)
        if known:
            items = range(start, stop, step)
            if len(items) <= UNROLL_LOOPS or self.code.symbolic:
                self.unrolled_loop(node, frame, [element(self, i) for i in items])
                return
        if not isinstance(node.target, ast.Name) and element is None:
            raise Unsupported("loop target")

        # Each loop has its own counter, so a loop inside it keeps the outer one.
        counter = f"\0i{id(node)}"
        if runtime(step):
            raise Unsupported("range with a runtime step")

        def condition(names):
            # Counting down ends below the stop, counting up above it.
            return self.code.compare("<" if step > 0 else ">", names[counter], self.as_scalar(stop))

        # Counting up by one between two known numbers, the counter stays between them in the
        # body: an array it indexes there needs no check of its range.
        low, high = _known_int(start), _known_int(stop)
        within = (low, high) if (low is not None and high is not None and 0 <= low <= high
                                 and not runtime(step) and step == 1) else None

        def body(names, loop_frame):
            index = names[counter]
            if within is not None and isinstance(index, Scalar) and index.kind == "i":
                index.within = within
            self.assign(node.target, element(self, index), loop_frame)
            self.statements(node.body, loop_frame)

        def advance(names):
            names[counter] = self.code.add(names[counter], self.as_scalar(step))

        try:
            self.runtime_loop(node, frame, {counter: self.as_scalar(start)}, condition, body, advance)
        except NeedsUnroll:
            if not known:
                raise Unsupported("loop needs known indices")
            items = range(start, stop, step)
            if len(items) > most(frame):
                raise Unsupported("loop too long to unroll")
            self.unrolled_loop(node, frame, [element(self, i) for i in items])

    def s_While(self, node, frame):
        # Iterations whose test is known are run here; the rest becomes a loop.
        target = LoopTarget()
        for _ in range(MAX_UNROLL):
            test = self.boolean(self.expression(node.test, frame))
            if runtime(test):
                break
            if not self.known_truth(test):
                self.statements(node.orelse, frame)
                return
            frame.loops.append(target)
            target.continues = []
            self.merging += 1
            try:
                try:
                    self.statements(node.body, frame)
                    paths = [(self.code.position(), dict(frame.names))]
                except Exit:
                    paths = []
            finally:
                self.merging -= 1
                frame.loops.pop()
            paths += target.continues
            if target.breaks:
                raise Unsupported("break in a known while loop on a runtime branch")
            if not paths:
                raise Exit
            frame.names.clear()
            frame.names.update(self.code.merge(paths, self))
        else:
            raise Unsupported("while loop too long to unroll")

        def condition(names):
            names_frame = Frame(frame.function, names, frame.globals, frame.closure)
            value = self.boolean(self.expression(node.test, names_frame))
            if not runtime(value):
                return self.code.constant(bool(value))
            return value

        def body(names, loop_frame):
            self.statements(node.body, loop_frame)

        self.runtime_loop(node, frame, {}, condition, body, None)

    def runtime_loop(self, node, frame, extra, condition, body, advance):
        """Emit a loop whose test is evaluated at runtime.

        A first pass, whose code is thrown away, finds the names the body
        changes and the type each must have; see ``Emitter.settled_loop``.
        """
        names = dict(frame.names)
        names.update(extra)
        count = len(frame.returns)

        def discard():
            # Returns seen in a discarded pass refer to discarded code.
            del frame.returns[count:]

        def one_pass(current):
            return self._loop_pass(node, frame, current, condition, body, advance)

        result = self.code.settled_loop(names, one_pass, node, discard, _assigned(node) | set(extra))
        for key in extra:
            result.pop(key, None)
        frame.names.clear()
        frame.names.update(result)
        if node.orelse:
            flag = _broke(node)
            test = ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=flag, ctx=ast.Load()))
            clause = ast.copy_location(ast.If(test=ast.copy_location(test, node), body=node.orelse, orelse=[]), node)
            ast.fix_missing_locations(clause)
            self.statement(clause, frame)
            frame.names.pop(flag, None)

    def _loop_pass(self, node, frame, names, condition, body, advance):
        """One pass through test and body; returns (test, continue paths, exit paths)."""
        test = condition(names)
        enter, leave = self.code.branch(test.value if isinstance(test, Scalar) else test)
        exits = [(leave, dict(names))]
        self.code.goto(enter)
        target = LoopTarget()
        loop_names = dict(names)
        loop_frame = Frame(frame.function, loop_names, frame.globals, frame.closure)
        loop_frame.returns = frame.returns
        loop_frame.loops = frame.loops + [target]
        # The body is read once and runs as often as the loop turns.
        enter_region()
        try:
            body(loop_names, loop_frame)
            back = [(self.code.position(), loop_names)]
        except Exit:
            back = []
        except Exception as error:
            raise conditional(error) from None
        finally:
            leave_region()
        back += target.continues
        if advance is not None and back:
            merged = self.code.merge(back, self) if len(back) > 1 else back[0][1]
            if len(back) == 1:
                self.code.goto(back[0][0])
            advance(merged)
            back = [(self.code.position(), merged)]
        if node.orelse:
            # A flag tells the else clause, after the loop, whether a break left it.
            flag = _broke(node)
            exits = [(block, dict(names, **{flag: False})) for block, names in exits]
            exits += [(block, dict(names, **{flag: True})) for block, names in target.breaks]
        else:
            exits += target.breaks
        return back, exits

    def s_Break(self, node, frame):
        if not frame.loops:
            raise Unsupported("break outside loop")
        frame.loops[-1].breaks.append((self.code.position(), dict(frame.names)))
        raise Exit

    def s_Continue(self, node, frame):
        if not frame.loops:
            raise Unsupported("continue outside loop")
        frame.loops[-1].continues.append((self.code.position(), dict(frame.names)))
        raise Exit

    def lazily(self, value):
        """``iterate(value)``, with the items of a ``LocalOnce`` worked out as they are asked for."""
        if type(value) is LocalOnce:
            return value.take()
        return self.iterate(value)

    def iterate(self, value):
        """Items of a known sequence (or a runtime array along its first axis)."""
        if isinstance(value, Unbound):
            raise Unsupported(f"name {value.name} is {value.reason}")
        if isinstance(value, Array):
            if not value.shape:
                raise Unsupported("iterating over a 0-d array")
            return [self.library.getitem(self, value, i) for i in range(value.shape[0])]
        if isinstance(value, Scalar):
            raise Unsupported("iterating over a number")
        if isinstance(value, Chosen):
            raise Unsupported("iterating over a value that is one of several, which the code that runs decides")
        if isinstance(value, (str, bytes)):
            return list(value)
        try:
            items = self.library.items(self, value)
        except Unsupported:
            raise
        except TypeError as error:
            raise Unsupported(f"iteration: {error}") from None
        return items

    # ---- Expressions ---------------------------------------------------------------------
    def expression(self, node, frame):
        method = getattr(self, "e_" + type(node).__name__, None)
        if method is None:
            raise Unsupported(f"expression {type(node).__name__}")
        return method(node, frame)

    def e_Constant(self, node, frame):
        return node.value

    def e_Name(self, node, frame):
        return self.name(node.id, frame)

    def name(self, name, frame):
        names = frame.names
        if name in names:
            value = names[name]
            if isinstance(value, Unbound):
                raise Unsupported(f"name {name} is {value.reason}")
            return value
        if name in frame.closure:
            return frame.closure[name]
        if name in frame.globals:
            return self.context.global_value(self, frame.globals, name, frame.globals[name])
        if hasattr(builtins, name):
            # One of Python's own names, while the module gives none of its own under it.
            self.context.guard_no_global(frame.globals, name)
            return getattr(builtins, name)
        raise Unsupported(f"unknown name {name}")

    def e_Tuple(self, node, frame):
        return tuple(self.starred_items(node.elts, frame))

    def e_List(self, node, frame):
        return LocalList(self.starred_items(node.elts, frame))

    def e_Set(self, node, frame):
        items = self.starred_items(node.elts, frame)
        if any(contains_runtime(item) for item in items):
            raise Unsupported("set of runtime values")
        return set(items)

    def starred_items(self, nodes, frame):
        items = []
        for item in nodes:
            if isinstance(item, ast.Starred):
                items.extend(self.iterate(self.expression(item.value, frame)))
            else:
                items.append(self.expression(item, frame))
        return items

    def e_Dict(self, node, frame):
        result = LocalDict()
        for key, value in zip(node.keys, node.values):
            if key is None:
                result.update(self.expression(value, frame))
                continue
            k = self.expression(key, frame)
            if contains_runtime(k):
                raise Unsupported("runtime dictionary key")
            result[k] = self.expression(value, frame)
        return result

    def e_JoinedStr(self, node, frame):
        # Each value once, in the order they are written; then the text, for each option of a
        # value that is chosen as the code runs.
        found = [None if isinstance(value, ast.Constant) else self.expression(value.value, frame)
                 for value in node.values]
        return self._joined(node, frame, found)

    def _joined(self, node, frame, found):
        for place, inner in enumerate(found):
            if isinstance(inner, Chosen):
                return self.each(inner, lambda option: self._joined(
                    node, frame, found[:place] + [option] + found[place + 1:]))
        parts = []
        for value, inner in zip(node.values, found):
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
                continue
            if contains_runtime(inner):
                return OPAQUE
            spec = "" if value.format_spec is None else self.expression(value.format_spec, frame)
            if spec is OPAQUE:
                return OPAQUE
            if value.conversion == ord("r"):
                inner = self.library.text_of(self, inner, "repr")
            elif value.conversion == ord("s"):
                inner = self.library.text_of(self, inner, "str")
            elif value.conversion == ord("a"):
                inner = self.library.text_of(self, inner, "repr")
                if inner is not OPAQUE:
                    inner = inner.encode("ascii", "backslashreplace").decode("ascii")
            text = self.library.formatted(self, inner, spec)
            if text is OPAQUE:
                return OPAQUE
            parts.append(text)
        return "".join(parts)

    def e_FormattedValue(self, node, frame):
        return OPAQUE

    def e_Attribute(self, node, frame):
        return self.attribute(self.expression(node.value, frame), self.private(node.attr, frame))

    @staticmethod
    def private(name, frame):
        """``name`` as Python knows it inside ``frame``'s function: ``__gain`` written in a class is ``_Class__gain``."""
        if not name.startswith("__") or name.endswith("__"):
            return name
        function = frame.function
        found = _private.get(function)
        if found is None:
            # The classes the function is written in, innermost last: what is followed by <locals> is a function.
            parts = getattr(function, "__qualname__", "").split(".")
            classes = [part for index, part in enumerate(parts[:-1])
                       if part != "<locals>" and (index + 1 >= len(parts) or parts[index + 1] != "<locals>")]
            found = _private[function] = classes[-1].lstrip("_") if classes else ""
        if not found:
            return name
        mangled = f"_{found}{name}"
        # Python wrote the name it uses into the function's code.
        return mangled if mangled in function.__code__.co_names else name

    def attribute(self, owner, name):
        if isinstance(owner, Unbound):
            raise Unsupported(f"name {owner.name} is {owner.reason}")
        if owner is OPAQUE:
            # The text itself is not there while the code is read: no method of it can be looked up.
            raise Unsupported("a text made from values of the solve is used for more than a message")
        if isinstance(owner, Chosen):
            return self.each(owner, lambda option: self.attribute(option, name))
        if runtime(owner):
            return self.library.runtime_attribute(self, owner, name)
        if name == "__class__" and type(owner) in (LocalList, LocalDict):
            # A list or a dictionary the function made, not the reader's class for it.
            return list if type(owner) is LocalList else dict
        return self.context.get_attribute(self, owner, name)

    def set_attribute(self, owner, name, value):
        if runtime(owner):
            raise Unsupported("attribute of a runtime value")
        if isinstance(value, Chosen):
            # What is kept is an object of Python, and which one it is, is known only as the code runs.
            raise Unsupported("keeping a value that is one of several, which the code that runs decides")
        if self.library.made_elsewhere(owner):
            raise Unsupported("giving a value to an object the function made, on one side of a test on a value "
                              "of the solve, or in a loop, that was made before it")
        self.context.set_attribute(self, owner, name, value)

    def e_Subscript(self, node, frame):
        owner = self.expression(node.value, frame)
        index = self.index_expression(node.slice, frame)
        if isinstance(index, Array) and index.dtype == "b":
            if not any(index is mask for mask in self.masks):
                raise Unsupported("indexing with a runtime mask")
            if not isinstance(owner, (Array, np.ndarray)) or np.shape(owner) != index.shape:
                raise Unsupported("boolean mask of another shape")
            return owner
        return self.item(owner, index)

    def item(self, owner, index):
        """``owner[index]``, for each option where one of them is chosen as the code runs."""
        if isinstance(owner, Chosen):
            return self.each(owner, lambda option: self.item(option, index))
        if isinstance(index, Chosen):
            return self.each(index, lambda option: self.item(owner, option))
        return self.library.getitem(self, owner, index)

    def index_expression(self, node, frame):
        if isinstance(node, ast.Slice):
            parts = [None if part is None else self.expression(part, frame)
                     for part in (node.lower, node.upper, node.step)]
            if any(runtime(p) for p in parts):
                raise Unsupported("slice with runtime bounds")
            return slice(*parts)
        if isinstance(node, ast.Tuple):
            return tuple(self.index_expression(item, frame) for item in node.elts)
        return self.expression(node, frame)

    def e_Starred(self, node, frame):
        raise Unsupported("starred expression")

    def e_UnaryOp(self, node, frame):
        operand = self.expression(node.operand, frame)
        op = type(node.op)
        if op is ast.Not:
            return self.logical_not(operand)
        return self.e_unary_value(op, operand)

    def e_unary_value(self, op, operand):
        if isinstance(operand, Chosen):
            return self.each(operand, lambda option: self.e_unary_value(op, option))
        if not runtime(operand):
            return self.library.known_unary(self, op, operand)
        if not of_two_kinds(operand):
            return self.library.unary(self, op, operand)
        try:
            result = self.library.unary(self, op, operand)
        except Unsupported:
            raise
        except Exception:
            raise Unsupported(f"arithmetic that fails for {TWO_KINDS}") from None
        if isinstance(result, Scalar):
            # The negative of a truth value is a whole number.
            kinds = frozenset("i" if kind == "b" else kind for kind in operand.mixed)
            result.mixed = kinds if len(kinds) > 1 else None
        return result

    def boolean(self, value):
        """``bool(value)``: a known bool or a runtime one, through ``__bool__`` and ``__len__``."""
        if isinstance(value, Unbound):
            raise Unsupported(f"name {value.name} is {value.reason}")
        for _ in range(8):
            if isinstance(value, Chosen):
                return self.each(value, self.boolean)
            if runtime(value):
                if isinstance(value, Scalar) and value.kind == "b":
                    return value
                return Scalar("b", self.truth(value))
            if isinstance(value, (bool, int, float, str, tuple, list, dict, type(None), np.generic)) \
                    or not hasattr(type(value), "__bool__") and not hasattr(type(value), "__len__"):
                return self.known_truth(value)
            function = python_method(value, "__bool__")
            if function is None and not hasattr(type(value), "__bool__"):
                function = python_method(value, "__len__")
            if function is None:
                return self.known_truth(value)
            value = self.inline(function, [value], {})
        raise Unsupported("truth value")

    def logical_not(self, value):
        truth = self.boolean(value)
        if runtime(truth):
            return self.code.logical_not(truth)
        return not truth

    def e_BinOp(self, node, frame):
        left = self.expression(node.left, frame)
        right = self.expression(node.right, frame)
        return self.binary(type(node.op), left, right)

    def binary(self, op, left, right, inplace=False):
        if isinstance(left, Unbound) or isinstance(right, Unbound):
            raise Unsupported("unbound name in arithmetic")
        if isinstance(left, Chosen):
            return self.each(left, lambda option: self.binary(op, option, right, inplace))
        if isinstance(right, Chosen):
            return self.each(right, lambda option: self.binary(op, left, option, inplace))
        if not contains_runtime(left) and not contains_runtime(right):
            return self.library.known_binary(self, _BINARY[op], left, right)
        if not of_two_kinds(left) and not of_two_kinds(right):
            return self.library.binary(self, op, left, right)
        # One of them is a whole number on one way and a float on another: what Python gives
        # is then of one kind or the other too, and an error may be one of one way alone.
        try:
            result = self.library.binary(self, op, left, right)
        except Unsupported:
            raise
        except Exception:
            raise Unsupported(f"arithmetic that fails for {TWO_KINDS}") from None
        if isinstance(result, Scalar):
            result.mixed = _kinds_given(op, kinds_of(left), kinds_of(right))
        return result

    def e_BoolOp(self, node, frame):
        # Short-circuit: later operands run only when needed.
        is_and = isinstance(node.op, ast.And)
        paths = []
        value = None
        named = self.named
        try:
            for index, item in enumerate(node.values):
                value = self.expression(item, frame)
                if paths:
                    self._named_on_one_way(named)
                else:
                    named = self.named
                last = index == len(node.values) - 1
                if last:
                    break
                truth = self.boolean(value)
                if not runtime(truth):
                    if truth != is_and:
                        break
                    continue
                condition = truth.value
                stop, go = self.code.branch(condition) if not is_and else self.code.branch(condition)[::-1]
                if not paths:
                    # What follows is worked out only where this one does not settle it.
                    enter_region()
                paths.append((stop, {"value": value}))
                self.code.goto(go)
        except Exit:
            if not paths:
                raise
            # An operand that raises wherever it is reached: the ways that were settled before
            # it are all that go on.
            raised = True
        except Exception as error:
            if paths:
                raise conditional(error) from None
            raise
        else:
            raised = False
        finally:
            if paths:
                leave_region()
        if not paths:
            return value
        if not raised:
            paths.append((self.code.position(), {"value": value}))
        merged = self.code.merge(paths, self)["value"]
        if isinstance(merged, Unbound):
            raise Unsupported("and/or of values that cannot be merged")
        return merged

    def e_Compare(self, node, frame):
        left = self.expression(node.left, frame)
        if len(node.ops) == 1:
            return self.compare(type(node.ops[0]), left, self.expression(node.comparators[0], frame))
        # a < b < c: each comparison runs only if the previous one held.
        paths = []
        result = None
        named = self.named
        try:
            for index, (op, item) in enumerate(zip(node.ops, node.comparators)):
                right = self.expression(item, frame)
                if paths:
                    self._named_on_one_way(named)
                else:
                    named = self.named
                result = self.compare(type(op), left, right)
                last = index == len(node.ops) - 1
                if runtime(result):
                    if not last:
                        go, stop = self.code.branch(self.truth(result))
                        if not paths:
                            enter_region()
                        paths.append((stop, {"value": result}))
                        self.code.goto(go)
                elif not self.known_truth(result) and not last:
                    break
                left = right
        except Exit:
            if not paths:
                raise
            # A comparison that raises wherever it is reached: the ways an earlier one settled go on.
            raised = True
        except Exception as error:
            if paths:
                raise conditional(error) from None
            raise
        else:
            raised = False
        finally:
            if paths:
                leave_region()
        if not paths:
            return result
        if not raised:
            paths.append((self.code.position(), {"value": result}))
        return self.code.merge(paths, self)["value"]

    def compare(self, op, left, right):
        if isinstance(left, Chosen):
            return self.each(left, lambda option: self.compare(op, option, right))
        if isinstance(right, Chosen):
            return self.each(right, lambda option: self.compare(op, left, option))
        if not contains_runtime(left) and not contains_runtime(right):
            return self.library.known_compare(self, _COMPARE[op], left, right)
        if op in (ast.Is, ast.IsNot):
            if not runtime(left) and not runtime(right):
                if left is not None and right is not None:
                    self.library.told_apart(left, right)
                return (left is right) == (op is ast.Is)
            if not runtime(left) or not runtime(right):
                known, other = (right, left) if runtime(left) else (left, right)
                if type(known) is bool and isinstance(other, Scalar) and other.kind == "b" and not other.numpy:
                    # A truth value of Python is one of two objects: it is True where it equals True.
                    same = self.library.compare(self, "==", other, known)
                    return same if op is ast.Is else self.logical_not(same)
                if isinstance(known, (int, float)) and type(known) is not bool and isinstance(other, Scalar):
                    # Python may or may not keep one object for equal numbers.
                    raise Unsupported("asking whether a number of the solve is one particular number")
                # A runtime number is never the same object as a known one of another kind.
                return op is ast.IsNot
            raise Unsupported("identity of runtime values")
        if op in (ast.In, ast.NotIn):
            return self.library.contains(self, left, right, op is ast.NotIn)
        return self.library.compare(self, _COMPARE_LLVM[op], left, right)

    def e_IfExp(self, node, frame):
        test = self.boolean(self.expression(node.test, frame))
        if not runtime(test):
            return self.expression(node.body if self.known_truth(test) else node.orelse, frame)
        then_position, else_position = self.code.branch(self.truth(test))
        paths = []
        named = self.named
        for position, item in ((then_position, node.body), (else_position, node.orelse)):
            self.code.goto(position)
            self.context.enter_branch(test)
            enter_region()
            try:
                value = self.expression(item, frame)
                self._named_on_one_way(named)
                paths.append((self.code.position(), {"value": value}))
            except Exit:
                # This side raises whatever it is given: the other side is all that goes on.
                pass
            except Exception as error:
                raise conditional(error) from None
            finally:
                leave_region()
                self.context.leave_branch()
        if not paths:
            raise Exit
        merged = self.code.merge(paths, self)["value"]
        if isinstance(merged, Unbound):
            raise Unsupported("conditional expression values cannot be merged")
        return merged

    def e_Call(self, node, frame):
        function_node = node.func
        args = self.starred_items(node.args, frame)
        kwargs = {}
        for keyword in node.keywords:
            if keyword.arg is None:
                mapping = self.expression(keyword.value, frame)
                kwargs.update(mapping)
            else:
                kwargs[keyword.arg] = self.expression(keyword.value, frame)
        if isinstance(function_node, ast.Attribute):
            owner = self.expression(function_node.value, frame)
            if isinstance(owner, Chosen):
                name = self.private(function_node.attr, frame)
                return self.each(owner, lambda option: self._method(option, name, args, kwargs))
            if runtime(owner):
                return self.library.runtime_method(self, owner, self.private(function_node.attr, frame), args, kwargs)
            if type(owner) is Super:
                found = self.attribute(owner, self.private(function_node.attr, frame))
                if isinstance(found, types.MethodType):
                    # The method of the class further up, not the object's own way to be evaluated.
                    return self.call(found.__func__, [found.__self__] + list(args), kwargs)
                return self.call(found, args, kwargs)
            if any(isinstance(value, Chosen) for value in args) and self.library.looks_for(
                    owner, self.private(function_node.attr, frame)):
                return self._method(owner, self.private(function_node.attr, frame), args, kwargs)
            method = self.library.known_method(self, owner, self.private(function_node.attr, frame), args, kwargs)
            if method is not NotImplemented:
                return method
            function = self.attribute(owner, self.private(function_node.attr, frame))
        else:
            function = self.expression(function_node, frame)
        if isinstance(function, Unbound):
            raise Unsupported(f"name {function.name} is {function.reason}")
        if function is super:
            return self.super_of(frame, args, kwargs)
        return self.call(function, args, kwargs)

    def _method(self, owner, name, args, kwargs):
        """``owner.name(...)`` for a known ``owner``."""
        if self.library.looks_for(owner, name):
            # Python looks for the value itself: each option of one that is chosen as the code runs.
            for place, value in enumerate(args):
                if isinstance(value, Chosen):
                    return self.each(value, lambda option: self._method(
                        owner, name, list(args[:place]) + [option] + list(args[place + 1:]), kwargs))
        method = self.library.known_method(self, owner, name, args, kwargs)
        if method is not NotImplemented:
            return method
        return self.call(self.attribute(owner, name), args, kwargs)

    def super_of(self, frame, args, kwargs):
        """``super()`` and ``super(kind, instance)`` as a ``Super`` for the reader to look attributes up on."""
        if kwargs or len(args) not in (0, 2) or contains_runtime(args):
            raise Unsupported("super() with other arguments")
        if args:
            start, instance = args
        else:
            # As Python finds them: the class the method was written in, and its first argument.
            start = frame.closure.get("__class__", OPAQUE)
            code = frame.function.__code__
            if not code.co_argcount:
                raise Unsupported("super() in a function without arguments")
            instance = frame.names.get(code.co_varnames[0], OPAQUE)
        if not isinstance(start, type) or isinstance(instance, (Unbound, Opaque)) or runtime(instance) \
                or isinstance(instance, type) or not isinstance(instance, start):
            raise Unsupported("super() of something other than an object of the class")
        return Super(start, instance)

    def e_Lambda(self, node, frame):
        raise Unsupported("lambda inside compiled code")

    def comprehension(self, node, frame, make, first=None):
        """List, set, dict comprehensions and generators over known sequences.

        ``first`` is what the first ``for`` goes through, where that was worked out before.
        """
        return list(self.comprehended(node, frame, make, first))

    def comprehended(self, node, frame, make, first=None):
        """The items of ``comprehension``, each worked out when it is asked for."""
        names = dict(frame.names)
        inner = Frame(frame.function, names, frame.globals, frame.closure)
        inner.outer = frame

        def walk(index):
            if index == len(node.generators):
                yield make(inner)
                return
            generator = node.generators[index]
            iterable = first[0] if index == 0 and first is not None else self.expression(generator.iter, inner)
            count = None if type(iterable) is LocalOnce else self.library.runtime_range(iterable)
            if count is not None:
                start, stop, step, element = count
                if runtime(start) or runtime(stop) or runtime(step):
                    raise Unsupported("comprehension over a runtime range")
                if len(range(start, stop, step)) > most(frame):
                    raise Unsupported("comprehension too long")
                items = (element(self, i) for i in range(start, stop, step))
            else:
                items = self.lazily(iterable)
                if type(iterable) is not LocalOnce and len(items) > most(frame):
                    raise Unsupported("comprehension too long")
            limit = most(frame)
            for turn, item in enumerate(items):
                if turn >= limit:
                    raise Unsupported("comprehension too long")
                self.assign(generator.target, item, inner)
                keep = True
                for condition in generator.ifs:
                    test = self.boolean(self.expression(condition, inner))
                    if runtime(test):
                        raise Unsupported("comprehension filter on a runtime value")
                    if not self.known_truth(test):
                        keep = False
                        break
                if keep:
                    yield from walk(index + 1)

        return walk(0)

    def e_ListComp(self, node, frame):
        return LocalList(self.comprehension(node, frame, lambda inner: self.expression(node.elt, inner)))

    def e_GeneratorExp(self, node, frame):
        # What its first ``for`` goes through is worked out where the generator is written,
        # everything else where its items are asked for, with the names as they are then.
        first = (self.expression(node.generators[0].iter, frame),)
        return LocalOnce(lambda: self.comprehended(
            node, frame, lambda inner: self.expression(node.elt, inner), first))

    def e_SetComp(self, node, frame):
        items = self.comprehension(node, frame, lambda inner: self.expression(node.elt, inner))
        if any(contains_runtime(item) for item in items):
            raise Unsupported("set of runtime values")
        return set(items)

    def e_DictComp(self, node, frame):
        pairs = self.comprehension(
            node, frame, lambda inner: (self.expression(node.key, inner), self.expression(node.value, inner)))
        return LocalDict(pairs)

    def e_NamedExpr(self, node, frame):
        value = self.expression(node.value, frame)
        self.named += 1
        self.assign(node.target, value, frame)
        # Inside a comprehension the name is one of the function around it.
        outer = frame.outer
        while outer is not None:
            self.assign(node.target, value, outer)
            outer = outer.outer
        return value

    def _named_on_one_way(self, before):
        """Refuse a name given with ``:=`` in a part of an expression that a value of the solve may skip.

        The parts of such an expression are joined by their value alone: the name would
        hold what was given there on every way.
        """
        if self.named != before:
            raise Unsupported("a name given with := where a value of the solve decides whether it is given")

    # ---- Helpers ---------------------------------------------------------------------------
    def as_scalar(self, value):
        if isinstance(value, Scalar):
            return value
        if isinstance(value, (bool, int, float, np.floating, np.integer, np.bool_)):
            return self.library.scalar_constant(self, value)
        if isinstance(value, Array) and value.size == 1:
            return self.code.load(value, 0)
        raise Unsupported(f"expected a number, got {type(value).__name__}")


def _kinds_given(op, left, right):
    """The kinds of number that Python's ``left op right`` may give, for the kinds each side may be; None where it is one."""
    if left is None or right is None or op is ast.Div:
        return None
    kinds = set()
    for a in left:
        for c in right:
            if "f" in (a, c):
                kinds.add("f")
            elif a == c == "b" and op in (ast.BitAnd, ast.BitOr, ast.BitXor):
                kinds.add("b")
            else:
                kinds.add("i")
                if op is ast.Pow:
                    # A whole number to a negative whole power is a float.
                    kinds.add("f")
    return frozenset(kinds) if len(kinds) > 1 else None


# The method Python asks first for each operator written with ``=``.
_IN_PLACE = {
    ast.Add: "__iadd__", ast.Sub: "__isub__", ast.Mult: "__imul__", ast.Div: "__itruediv__",
    ast.FloorDiv: "__ifloordiv__", ast.Mod: "__imod__", ast.Pow: "__ipow__", ast.MatMult: "__imatmul__",
    ast.BitAnd: "__iand__", ast.BitOr: "__ior__", ast.BitXor: "__ixor__", ast.LShift: "__ilshift__",
    ast.RShift: "__irshift__",
}


# What an operator such as ``+=`` or ``|=`` changes where it lies, in Python.
_CHANGED_IN_PLACE = (list, dict, set, bytearray, collections.deque, array.array)


class NeedsUnroll(Unsupported):
    """A loop body needs its index to be known; the loop is unrolled instead."""
