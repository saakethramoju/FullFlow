"""The operations of the ready-made evaluator, by number. ``engine.c`` has the same lists."""

from __future__ import annotations

NAMES = (
    "HALT", "MOV", "ADD", "SUB", "MUL", "DIV", "NEG", "POW", "ROOT", "MATH", "MAX2", "MIN2", "ABS",
    "LT", "LE", "GT", "GE", "EQ", "NE", "NOT", "JMP", "JZ", "JNZ", "FAIL",
    "TAKE", "GIVE", "ROW", "RATE", "SHIFT", "PAST", "KEEP", "OLDER", "SCALAR", "HELD", "CALL", "INTERP", "CELL",
    "LERP", "STEP_SIZE", "RATE_ROW", "MOVE", "PYSTEP", "CLOSE", "ROW_HELD", "GIVE_HELD", "RATE_OF",
    "WORK_GET", "WORK_PUT", "OUTSIDE", "RANGE", "RANGE_LOG",
    "NDIV", "NPOW", "NMATH", "NMAX2", "NMIN2", "SPECIAL", "LERPN", "SMOOTH",
    "PRIOR",
    "MANY", "PICK", "ATAN2", "HYPOT", "SUM", "RUN", "SOLVE", "FETCH", "SEARCH", "LOAD", "PUT", "MOD",
    "EVERY",
    "SAME", "KEPT",
)
globals().update({name: number for number, name in enumerate(NAMES)})

# Which operations, and which numbers of a model, the library is told with: ``engine.c`` has the same
# number, and a library that was built for another is not used.
VERSION = 30

MATH_NAMES = (
    "sqrt", "exp", "expm1", "log", "log10", "log2", "log1p", "sin", "cos", "tan", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "erf", "erfc", "fabs", "degrees", "radians",
    "floor", "ceil", "trunc", "cbrt", "sign",
)
MATH_NUMBER = {name: number for number, name in enumerate(MATH_NAMES)}

# How a function stops, as ``emit.ERRORS``.
ZERO_DIVISION, VALUE_ERROR, OVERFLOW_ERROR, INDEX_ERROR, ERROR, PYTHON = 2, 3, 4, 5, 6, 8

# Which of an operation's four places are places among the values: those are moved when
# the code of a class is given to one of its components. The others are counts, numbers
# of a function, or places in another buffer.
_VALUES = {
    "MOV": "vv", "ADD": "vvv", "SUB": "vvv", "MUL": "vvv", "DIV": "vvv", "NEG": "vv", "POW": "vvv",
    "ROOT": "vv", "MATH": "vv", "MAX2": "vvv", "MIN2": "vvv", "ABS": "vv",
    "LT": "vvv", "LE": "vvv", "GT": "vvv", "GE": "vvv", "EQ": "vvv", "NE": "vvv", "NOT": "vv",
    "JZ": "v", "JNZ": "v", "TAKE": "v", "GIVE": "-v", "ROW": "-v-v", "RATE": "vvv", "SHIFT": "-v",
    "PAST": "v", "KEEP": "-v", "OLDER": "v", "SCALAR": "v", "HELD": "-v", "INTERP": "vv",
    "MOVE": "vv", "WORK_GET": "v", "WORK_PUT": "-v", "RANGE": "vv-v", "RANGE_LOG": "vv-v", "CELL": "vv",
    "LERP": "vv", "LERPN": "vv", "SMOOTH": "vv", "PRIOR": "vv", "CLOSE": "vvv",
    "NDIV": "vvv", "NPOW": "vvv", "NMATH": "vv", "NMAX2": "vvv", "NMIN2": "vvv", "SPECIAL": "vv",
    "PICK": "vvv", "ATAN2": "vvv", "HYPOT": "vvv", "SUM": "vv", "RUN": "vv", "SOLVE": "vvv",
    "FETCH": "vv", "SEARCH": "vv", "LOAD": "v", "PUT": "vvv", "MOD": "vvv",
}
# Those of which one place stands for a table, by the columns that hold its number.
TABLED = {"INTERP": (2, 3), "FETCH": (2,), "SEARCH": (2,), "LOAD": (2,)}
TABLED_NUMBERS = {globals()[_name]: _columns for _name, _columns in TABLED.items()}
# For each operation, a row of four flags.
MOVED = [[False] * 4 for _ in NAMES]
for _name, _places in _VALUES.items():
    for _index, _kind in enumerate(_places):
        MOVED[globals()[_name]][_index] = _kind == "v"

# An operation gives a number to the first of its places among the values and reads the
# others, but for the two jumps, which read their first.
GIVES = [False] * len(NAMES)
READS = [[False] * 4 for _ in NAMES]
for _name, _places in _VALUES.items():
    for _index, _kind in enumerate(_places):
        if _kind != "v":
            continue
        if _index == 0 and _name not in ("JZ", "JNZ"):
            GIVES[globals()[_name]] = True
        else:
            READS[globals()[_name]][_index] = True

# These keep what lay there before where their test fails, or everywhere but in one place.
READS[globals()["PICK"]][0] = READS[globals()["PUT"]][0] = True
# One operation for each row of a table of places, as ``reader.Stretch`` keeps it: the number of the table,
# the operation, and the number of the function it takes. No operation of the library.
EACH = len(NAMES)
GIVES.append(False)
READS.append([False] * 4)
MOVED.append([False] * 4)

# The programs of a model, by number. The first five are the ones the step loop calls by name.
PLAIN, COMMANDS, ACCEPT, PREDICT, DERIVE, COMMIT, RECORD, HELD_ROWS, FORMULAS, RESTART, BASES, INPUTS = range(12)
