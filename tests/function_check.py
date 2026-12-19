"""Compile a function of numbers and run it, to compare with Python."""

import ctypes

import numpy as np

from fullflow.Engine.compiler import jit
from fullflow.Engine.compiler.context import Context, Layout
from fullflow.Engine.compiler.emit import DP, I32, Array, Emitter, Scalar
from fullflow.Engine.compiler.library import Library
from fullflow.Engine.compiler.reader import Reader


def compiled(function, inputs, shape=(), text=None):
    """``function`` of ``inputs`` numbers as machine code; returns call(*numbers) -> (status, result).

    A list given as ``text`` gets the program's text added to it.
    """
    from llvmlite import ir

    module = jit.new_module("check")
    entry = ir.Function(module, ir.FunctionType(I32, [DP, DP, DP]), "f")
    code = Emitter(entry, 0)
    context = Context(Layout(), {name: (entry.args[0], None) for name in ("values", "previous", "second")})
    library = Library(context)
    reader = Reader(code, context, library)
    code.reader = reader
    x = Array("f", (inputs,), entry.args[1], None)
    args = []
    for i in range(inputs):
        value = code.load(x, i)
        value.numpy = False
        args.append(value)
    result = reader.call(function, args)
    out = Array("f", shape, entry.args[2], None)
    if isinstance(result, Array):
        code.copy_into(out, result)
    else:
        code.store(out, 0, result if isinstance(result, Scalar) else library.scalar_constant(reader, result))
    code.finish()
    if text is not None:
        text.append(str(module))
    machine = jit.Library(module)
    for index, data in enumerate(context.constants):
        machine.set_pointer(f"constant_{index}", data.ctypes.data)
    pointer = ctypes.POINTER(ctypes.c_double)
    run = machine.function("f", ctypes.c_int32, pointer, pointer, pointer)

    def call(*numbers, _keep=machine):
        values = np.array(numbers, dtype=float)
        result = np.zeros(max(1, int(np.prod(shape))))
        scratch = np.zeros(4)
        status = run(scratch.ctypes.data_as(pointer), values.ctypes.data_as(pointer),
                     result.ctypes.data_as(pointer))
        return status, (result[0] if shape == () else result.reshape(shape))
    return call
