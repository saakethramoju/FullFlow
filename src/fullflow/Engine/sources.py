"""Finds the text a function was written as, and makes sure that it is the code that runs.

A file can be edited after the program loaded it, and a notebook can run a cell
again. Whoever reads a function from its text asks here, so that what is read is
what Python runs.
"""

from __future__ import annotations

import __future__
import ast
import os
import sysconfig
import types
from collections import deque


class NoSource(Exception):
    """The text of a function is not at hand, or is no longer what runs; the message says which."""


_trees = {}
_modules = {}
_indexes = {}
# The lines of each file that was asked for since the last solve ended, and the code each compiles to.
_texts = {}
_codes = {}


def _lines(filename):
    """The lines of a source file as it is on disk now.

    Python keeps the lines it has read. A file that was edited since, and loaded
    again as a notebook or ``importlib.reload`` does, would be read as it was.
    """
    lines = _texts.get(filename)
    if lines is None:
        _modules.pop(filename, None)
        _indexes.pop(filename, None)
        _codes.pop(filename, None)
        _imports.pop(filename, None)
        lines = _texts[filename] = _read(filename)
    return lines


def _read(filename):
    """The lines of a file as Python reads its source, each ending with a newline; none where there is no text."""
    try:
        with open(filename, "rb") as file:
            data = file.read()
    except (OSError, ValueError):
        data = None
    if data is not None and not data.startswith(b"\xef\xbb\xbf"):
        # UTF-8, unless one of the first two lines names another encoding.
        second = data.find(b"\n", data.find(b"\n") + 1)
        if b"coding" not in (data if second < 0 else data[:second]):
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = None
            if text is not None:
                parts = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
                lines = [part + "\n" for part in parts[:-1]]
                if parts[-1]:
                    lines.append(parts[-1] + "\n")
                return lines
    # A cell of a notebook, a file in another encoding, or code that was given its text in another way.
    import linecache

    linecache.checkcache(filename)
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


def _lambdas_at(filename, line):
    """The lambdas that begin on ``line`` of a source file, in the order of ``ast.walk``; None without source.

    Only what holds that line is looked through: a whole file takes a millisecond and more.
    """
    module = _module_tree(filename)
    if module is None:
        return None
    if filename in _indexes and _indexes[filename] is not None:
        return _indexes[filename][1].get(line, [])
    found = []
    todo = deque([module])
    while todo:
        node = todo.popleft()
        if isinstance(node, ast.Lambda) and node.lineno == line:
            found.append(node)
        for child in ast.iter_child_nodes(node):
            first = getattr(child, "lineno", None)
            if first is not None:
                # A decorator is written above the line that the definition begins on.
                first = min([first] + [above.lineno for above in getattr(child, "decorator_list", ())])
                if not first <= line <= child.end_lineno:
                    continue
            todo.append(child)
    return found


def forget_sources():
    """Let go of the parsed source files; the functions that were read stay.

    A parsed file is tens of thousands of objects, of which the functions a model
    uses are a small part. Kept for good, they make every later pass of Python's
    garbage collector longer. A model that is read again finds its functions; a
    file is parsed again when another of its functions is wanted.
    """
    _modules.clear()
    _indexes.clear()
    _texts.clear()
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
_OWN = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
_INSTALLED = None
_installed = {}


def _is_installed(filename):
    found = _installed.get(filename)
    if found is None:
        global _INSTALLED
        if _INSTALLED is None:
            # Asked for once, where a file is first looked up: finding these places takes longer than a small solve.
            _INSTALLED = tuple(sorted({os.path.normcase(os.path.realpath(path)) + os.sep for path in (
                _OWN, *(sysconfig.get_paths().get(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")),
            ) if path}))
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
    if nodes is not None:
        # A line may go on with another statement after its import: ``import math; x = math.pi``.
        nodes = [node for node in nodes if isinstance(node, (ast.Import, ast.ImportFrom))]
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
    if filename.startswith(_OWN):
        # FullFlow's own: said by the name of the file alone.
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
    if _is_installed(filename):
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
        # Inside ``if 1:`` an indented statement parses with its columns as they are. The empty
        # lines before it give every line the number that it has in its file.
        tree = ast.parse("\n" * (first - 2) + "if 1:\n" + source if indent else "\n" * (first - 1) + source)
    except (SyntaxError, ValueError):
        return None
    body = tree.body[0].body if indent else tree.body
    if len(body) != 1 or not isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) \
            or body[0].name != code.co_name:
        return None
    return body[0]


def made(function, tree):
    """Give ``function``, which FullFlow wrote itself from ``tree``, its text: it lies in no file."""
    _trees[function.__code__] = tree


def function_tree(function):
    """The syntax tree of ``function`` (a def or lambda), cached per code object."""
    code = function.__code__
    cached = _trees.get(code)
    if cached is not None:
        return cached
    tree = _own_lines(code)
    if tree is not None:
        if isinstance(tree, ast.AsyncFunctionDef):
            raise NoSource("async function")
        if not _is_what_runs(tree, code):
            raise NoSource(f"the source file of {code.co_name} was changed after the program loaded it")
        _trees[code] = tree
        return tree
    if code.co_name == "<lambda>":
        lambdas = _lambdas_at(code.co_filename, code.co_firstlineno)
        if lambdas is None:
            raise NoSource(f"no source for {code.co_name}")
        # The lambda of that line whose body holds all the code does, and the innermost such one.
        found = sorted((node for node in lambdas if _within(code, node)), key=_span)[:1]
    else:
        index = _module_index(code.co_filename)
        if index is None:
            raise NoSource(f"no source for {code.co_name}")
        found = index[0].get((code.co_name, code.co_firstlineno), ())
    if len(found) != 1:
        raise NoSource(f"cannot locate the source of {code.co_qualname}")
    tree = found[0]
    if isinstance(tree, ast.AsyncFunctionDef):
        raise NoSource("async function")
    if not _is_what_runs(tree, code):
        raise NoSource(f"the source file of {code.co_name} was changed after the program loaded it")
    _trees[code] = tree
    return tree
