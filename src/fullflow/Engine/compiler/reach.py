"""Whether a function can reach a State without being given it.

A function that a Lookup calls is taken as a function of its inputs: its last
results are kept and given again for the same inputs. One that can read the
network on its own may give another result for the same inputs. This file
needs none of the compiler.
"""

from __future__ import annotations

import collections
import functools
import os
import sys
import types

import numpy as np

_ATOMS = (float, int, bool, str, bytes, type(None))
# Packages that hold no State of a model, beside Python's own modules.
_KNOWN = ("numpy", "scipy", "fullflow")
# How many functions and classes are looked at for one function, and how deep into a package that was installed.
_MANY = 2000
_DEEP = 3


def _holds_network(value, depth=0):
    """True when ``value`` is, or holds, a State, a Component or a Network."""
    from fullflow.System.Component import Component
    from fullflow.System.Network import Network
    from fullflow.System.State import is_state_like

    if isinstance(value, (Component, Network)) or is_state_like(value):
        return True
    kind = type(value)
    if kind in _ATOMS or depth >= 3 or isinstance(value, (
            np.ndarray, np.generic, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)):
        return False
    # Also a list or a dictionary of a kind of its own, as a named tuple is.
    if isinstance(value, (list, tuple, set, frozenset, collections.deque)):
        return any(_holds_network(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return any(_holds_network(item, depth + 1) for item in value.values())
    return depth < 2 and any(_holds_network(item, depth + 1) for item in _own(value))


def _own(value):
    """What an object holds under names of its own, without asking it: in its ``__dict__``, and in its slots."""
    try:
        held = list(object.__getattribute__(value, "__dict__").values())
    except (AttributeError, TypeError):
        held = []
    for klass in type(value).__mro__:
        slots = klass.__dict__.get("__slots__", ())
        for name in (slots,) if type(slots) is str else slots:
            member = klass.__dict__.get(name)
            if type(member) is types.MemberDescriptorType:
                try:
                    held.append(member.__get__(value))
                except AttributeError:
                    pass
    return held


def _names(code):
    """Every name the code object and the functions written inside it refer to."""
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            names |= _names(constant)
    return names


_READERS = {}


def _holds(value, seen):
    """``_holds_network(value)``, worked out once for all the functions of ``seen`` that name ``value``."""
    key = ("held", id(value))
    found = seen.get(key)
    if found is None:
        found = seen[key] = _holds_network(value)
    return found


def _folders():
    """The folders of Python's own modules and of the packages that hold no State of a model."""
    found = [os.path.dirname(os.__file__)]
    for name in _KNOWN:
        file = getattr(sys.modules.get(name), "__file__", None)
        if file:
            found.append(os.path.dirname(file))
    return tuple(os.path.normcase(os.path.join(folder, "")) for folder in found)


def _file(held):
    """The file that ``held``, a module, a function or a class, is written in; None for one of Python itself."""
    if isinstance(held, types.FunctionType):
        return held.__code__.co_filename
    if isinstance(held, types.ModuleType):
        module = held
    else:
        name = getattr(held, "__module__", None)
        module = sys.modules.get(name) if type(name) is str else None
        if not isinstance(module, types.ModuleType):
            return ""
    file = module.__dict__.get("__file__")
    if type(file) is not str:
        return None if module.__dict__.get("__name__") in sys.builtin_module_names else ""
    return file


def _known(held, seen):
    """Whether ``held``, a module, a function or a class, holds no State of a model: by the file that it is written in.

    Not by its name: a function made with ``functools.wraps`` has the name of the module of another.
    """
    file = _file(held)
    if file is None or file.startswith("<frozen "):
        return True
    folders = seen.get("folders")
    if folders is None:
        folders = seen["folders"] = _folders()
    file = os.path.normcase(file)
    # What is installed beside Python's own modules is not Python's own.
    return file.startswith(folders[1:]) or file.startswith(folders[0]) and not _beside(file[len(folders[0]):])


def _beside(file):
    """Whether ``file`` lies where packages are installed."""
    return "site-packages" in file or "dist-packages" in file


def _installed(held):
    """Whether ``held`` is of a package that was installed: such a one is looked into as far as ``_DEEP``."""
    return _beside(_file(held) or "")


def _named(module, names, seen, inner=True, looked=None):
    """What ``module`` holds under ``names``, and with ``inner`` what the modules among that hold under them."""
    looked = set() if looked is None else looked
    if id(module) in looked or _known(module, seen):
        return
    looked.add(id(module))
    members = vars(module)
    for name in names:
        if name in members:
            held = members[name]
            if not isinstance(held, types.ModuleType):
                yield held
            elif inner:
                yield from _named(held, names, seen, inner, looked)


def _held_by(function, seen):
    """What ``function`` holds or names: a function, a class, or an object that is called."""
    if isinstance(function, functools.partial):
        return [function.args, function.keywords, function.func]
    if isinstance(function, types.MethodType):
        return [function.__self__, function.__func__]
    if isinstance(function, type):
        held = []
        for klass in function.__mro__:
            if klass is object or _known(klass, seen):
                continue
            methods = _installed(klass)
            for member in vars(klass).values():
                if isinstance(member, property):
                    held.extend((member.fget, member.fset))
                elif isinstance(member, (staticmethod, classmethod)):
                    held.append(member.__func__)
                elif not methods or isinstance(member, types.FunctionType):
                    # A method, or what a class of the model holds for all of its objects.
                    held.append(member)
        return held
    # What it holds under names of its own: the function that ``functools.wraps`` was given is there.
    held = _own(function)
    if not isinstance(function, types.FunctionType):
        # An object that is called: its class says how.
        return held + [type(function)]
    held += list(function.__defaults__ or ()) + list((function.__kwdefaults__ or {}).values())
    for cell in function.__closure__ or ():
        try:
            held.append(cell.cell_contents)
        except ValueError:
            continue
    if _known(function, seen):
        # What it was given when it was made is the model's; what its own module names is not.
        return held
    names = _names(function.__code__)
    scope = function.__globals__
    # A package that was installed is looked at as far as its own modules name things, as it was before.
    own = not _installed(function)
    for name in names:
        # A module that a function of the model imports as it runs is no name of its own module.
        found = scope[name] if name in scope else sys.modules.get(name) if own else None
        if isinstance(found, types.ModuleType):
            held.extend(member for member in _named(found, names, seen, own) if own or not isinstance(
                member, (types.FunctionType, types.MethodType, functools.partial, type)))
        elif name in scope:
            held.append(found)
    return held


def reads_network(function, seen=None, deep=0):
    """True when ``function`` can reach a State without being given it.

    A State, Component or Network in one of its globals, closure cells or
    default values, or in those of the functions and classes it names or
    holds, is one it may read whenever it runs. Functions without Python code
    have none, and those of ``_KNOWN`` are not looked into. The functions of a
    model's own files are followed to the last one, and those of a package
    that was installed ``_DEEP`` functions deep. One that leads to more than
    ``_MANY`` is taken to read: nobody looked.
    """
    # The functions that were looked at, and what was found of the objects that they name.
    seen = {} if seen is None else seen
    waiting = [(function, deep)]
    while waiting:
        function, deep = waiting.pop()
        if id(function) in seen:
            continue
        seen[id(function)] = True
        kind = function if isinstance(function, (types.FunctionType, type)) else type(function)
        deep = deep + 1 if _installed(kind) else 0
        if deep > _DEEP:
            continue
        seen[None] = seen.get(None, 0) + 1
        if seen[None] > _MANY:
            return True
        for item in _held_by(function, seen):
            if _holds(item, seen):
                return True
            for found in _callable(item, seen):
                # The objects that a package holds are its own: only its functions and classes are followed.
                if not deep or isinstance(found, (types.FunctionType, types.MethodType, functools.partial, type)):
                    waiting.append((found, deep))
    return False


def _callable(item, seen, depth=0):
    """The functions and classes that ``item`` is or holds, and the objects of it that a model made."""
    kind = type(item)
    if kind in _ATOMS or depth >= 3 or isinstance(item, (
            np.ndarray, np.generic, types.ModuleType, types.BuiltinFunctionType)):
        return
    if isinstance(item, (types.FunctionType, types.MethodType, functools.partial, type)):
        yield item
    elif isinstance(item, (list, tuple, set, frozenset, collections.deque, dict)):
        if ("held in", id(item)) not in seen:
            seen[("held in", id(item))] = True
            for part in item.values() if isinstance(item, dict) else item:
                yield from _callable(part, seen, depth + 1)
    else:
        # An object: the methods of its class may read, and so may what it holds. One of many in a list or a
        # dictionary is looked at by its class alone.
        yield item if depth == 0 else kind


def reads_alone(function):
    """``reads_network(function)``, found once for each function."""
    try:
        return _READERS[function]
    except Exception:   # noqa: BLE001 - not looked at yet, or one that cannot be kept
        pass
    try:
        found = reads_network(function)
    except Exception:   # noqa: BLE001 - an object that cannot be looked at may hold anything
        found = True
    try:
        if len(_READERS) > 1024:
            _READERS.clear()
        _READERS[function] = found
    except Exception:   # noqa: BLE001
        pass
    return found
