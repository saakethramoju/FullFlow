/* The ready-made evaluator.

   It runs a model's functions from lists of operations, so that nothing has to be
   made for a model before it can run. The step loop of
   ``Solvers/transient/stepping.code`` is linked with it and calls it for a
   model's rows, commands and what accepting a step does.

   An operation is five whole numbers: what to do, and four places. A place is
   an index into the model's buffer of values unless the operation says otherwise.
   Every operation gives the number that Python gives for the same line, and
   stops with the status that compiled code stops with where Python raises. */

#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(_WIN32)
#define FF_API __declspec(dllexport)
#else
#define FF_API __attribute__((visibility("default")))
#endif

/* The buffers a function is given, in the order of ``program._BUFFERS``; the model comes after them. */
enum { VALUES = 0, PREVIOUS = 2, SECOND = 3, X = 4, OUT = 6, SCALARS = 8, HELD_OUT = 9, WORK = 13, MODEL = 16 };

/* How a function stops, as ``emit.ERRORS``. */
enum { OK = 0, ZERO_DIVISION = 2, VALUE_ERROR = 3, OVERFLOW_ERROR = 4, INDEX_ERROR = 5, ERROR = 6, PYTHON = 8 };

/* A function that runs in Python: where its inputs lie and where its results go, and the last
   inputs it was called with, with what it gave for them. */
#define OUTSIDE_ROWS 2
typedef struct {
    int64_t inputs, outputs;
    const int64_t *in, *out;
    double *memo;                    /* OUTSIDE_ROWS rows of inputs followed by outputs */
    int64_t stamps[OUTSIDE_ROWS];    /* when each row was last used; 0 for a row that holds nothing */
    int64_t clock;
} Outside;

/* A block of operations that is left out where it would run on the numbers it ran on last; see ``ready/same.py``. */
typedef struct {
    int64_t reads, before, gives;       /* how many numbers it reads, of now and of a step before, and gives */
    const int64_t *read, *past, *give;  /* and where they lie */
    double *memo;                       /* the numbers it read last, and those it gave for them */
    int64_t stamp;                      /* ``turn`` of the model when the memo was filled; 0 for one that holds nothing */
    int64_t open;                       /* whether the block runs now, to fill the memo at its end */
    int64_t rest, missed;               /* for how many runs it is not looked at; how often its numbers were others, of late */
} Same;

/* A block whose numbers are others most of the time is looked at again only after so many runs. */
#define LEFT_OUT -1     /* what ``ready_one`` gives for a block that machine code is to leave out */
#define MISSED 24
#define REST 200

typedef struct {
    const int32_t **code;            /* every list of operations of the model, by its number */
    const int32_t *called[15];       /* the fifteen that the step loop calls by name; NULL where the model has none */
    int (*python)(int64_t);          /* runs step ``index`` in Python; 1 when it ran */
    int64_t step;                    /* where the time a rate is taken over lies among the values, or -1 */
    double **tables;                 /* the tables of the model, each where it lies */
    int64_t *lengths;                /* and how many numbers each holds */
    int64_t *calls;                  /* how often each list ran */
    int64_t *widths;                 /* how long a row of each table is */
    Outside *outside;                /* the functions that run in Python */
    void **functions;                /* the functions of other libraries that are called where they lie */
    int (**native)(double **);       /* machine code made from each list, by its number; NULL where there is none */
    int (*fast[15])(double **);      /* the same for the fifteen the step loop calls by name */
    int64_t natives;                 /* how many lists ``native`` holds: those written later have none */
    int64_t *starts;                 /* where a table begins that lies among the values, else -1 */
    Same *blocks;                   /* the blocks that are left out where their numbers are the same */
    int64_t turn;                    /* one more each time Python may have changed what the blocks do not look at */
    /* What ``model_onward`` works with: the director and what it is told, the time step of the run, how close
       the rates have to be, and how often it evaluated the model. */
    void *director;
    const int64_t *told;
    double nominal, close;
    int64_t looked;
} Model;

/* The operations. ``ready/ops.py`` has the same list. */
enum {
    HALT, MOV, ADD, SUB, MUL, DIV, NEG, POW, ROOT, MATH, MAX2, MIN2, ABS,
    LT, LE, GT, GE, EQ, NE, NOT, JMP, JZ, JNZ, FAIL,
    TAKE, GIVE, ROW, RATE, SHIFT, PAST, KEEP, OLDER, SCALAR, HELD, CALL, INTERP, CELL, LERP,
    STEP_SIZE, RATE_ROW, MOVE, PYSTEP, CLOSE, ROW_HELD, GIVE_HELD, RATE_OF, WORK_GET, WORK_PUT,
    OUTSIDE, RANGE, RANGE_LOG,
    NDIV, NPOW, NMATH, NMAX2, NMIN2, SPECIAL, LERPN, SMOOTH,
    PRIOR,
    MANY, PICK, ATAN2, HYPOT, SUM, RUN, SOLVE, FETCH, SEARCH, LOAD, PUT, MOD, EVERY,
    SAME, KEPT,
};

/* The functions of ``MATH``, by number. */
enum {
    M_SQRT, M_EXP, M_EXPM1, M_LOG, M_LOG10, M_LOG2, M_LOG1P, M_SIN, M_COS, M_TAN, M_ASIN, M_ACOS, M_ATAN,
    M_SINH, M_COSH, M_TANH, M_ASINH, M_ACOSH, M_ATANH, M_ERF, M_ERFC, M_FABS, M_DEGREES, M_RADIANS,
    M_FLOOR, M_CEIL, M_TRUNC, M_CBRT, M_SIGN,
};

/* The routines of the C library, called where ``ready_math`` says they lie: that is where Python and
   the code that is made for a model call them, so that all three round the last digit alike. Until it
   is told, each is the one this library was linked with. ``ready/library.py`` has the same order. */
enum {
    R_POW, R_EXP, R_EXPM1, R_LOG, R_LOG10, R_LOG2, R_LOG1P, R_SIN, R_COS, R_TAN, R_ASIN, R_ACOS, R_ATAN,
    R_SINH, R_COSH, R_TANH, R_ASINH, R_ACOSH, R_ATANH, R_ERF, R_ERFC, R_CBRT, ROUTINES,
    R_ATAN2 = ROUTINES, R_HYPOT, ALL_ROUTINES,
};
static double (*power)(double, double) = pow;
static double (*angle)(double, double) = atan2;
static double (*length)(double, double) = hypot;
static double (*routines[ROUTINES])(double) = {
    0, exp, expm1, log, log10, log2, log1p, sin, cos, tan, asin, acos, atan,
    sinh, cosh, tanh, asinh, acosh, atanh, erf, erfc, cbrt,
};

FF_API void ready_math(void *const *found)
{
    if (found[R_POW]) power = (double (*)(double, double))found[R_POW];
    for (int index = R_POW + 1; index < ROUTINES; index++)
        if (found[index]) routines[index] = (double (*)(double))found[index];
    if (found[R_ATAN2]) angle = (double (*)(double, double))found[R_ATAN2];
    if (found[R_HYPOT]) length = (double (*)(double, double))found[R_HYPOT];
}

/* With what Python's ``math`` raises where ``checked``; NumPy raises nothing. */
static int math1(int which, double x, double *out, int checked)
{
    double v;
    switch (which) {
    case M_SQRT: if (checked && (x < 0.0)) return VALUE_ERROR; v = sqrt(x); break;
    case M_EXP: v = routines[R_EXP](x); if (checked && (isfinite(x) && !isfinite(v))) return OVERFLOW_ERROR; break;
    case M_EXPM1: v = routines[R_EXPM1](x); if (checked && (isfinite(x) && !isfinite(v))) return OVERFLOW_ERROR; break;
    case M_LOG: if (checked && (!(x > 0.0))) return VALUE_ERROR; v = routines[R_LOG](x); break;
    case M_LOG10: if (checked && (!(x > 0.0))) return VALUE_ERROR; v = routines[R_LOG10](x); break;
    case M_LOG2: if (checked && (!(x > 0.0))) return VALUE_ERROR; v = routines[R_LOG2](x); break;
    case M_LOG1P: if (checked && (x <= -1.0)) return VALUE_ERROR; v = routines[R_LOG1P](x); break;
    case M_SIN: if (checked && (fabs(x) == INFINITY)) return VALUE_ERROR; v = routines[R_SIN](x); break;
    case M_COS: if (checked && (fabs(x) == INFINITY)) return VALUE_ERROR; v = routines[R_COS](x); break;
    case M_TAN: if (checked && (fabs(x) == INFINITY)) return VALUE_ERROR; v = routines[R_TAN](x); break;
    case M_ASIN: if (checked && (fabs(x) > 1.0)) return VALUE_ERROR; v = routines[R_ASIN](x); break;
    case M_ACOS: if (checked && (fabs(x) > 1.0)) return VALUE_ERROR; v = routines[R_ACOS](x); break;
    case M_ATAN: v = routines[R_ATAN](x); break;
    case M_SINH: v = routines[R_SINH](x); if (checked && (isfinite(x) && !isfinite(v))) return OVERFLOW_ERROR; break;
    case M_COSH: v = routines[R_COSH](x); if (checked && (isfinite(x) && !isfinite(v))) return OVERFLOW_ERROR; break;
    case M_TANH: v = routines[R_TANH](x); break;
    case M_ASINH: v = routines[R_ASINH](x); break;
    case M_ACOSH: if (checked && (x < 1.0)) return VALUE_ERROR; v = routines[R_ACOSH](x); break;
    case M_ATANH: if (checked && (fabs(x) >= 1.0)) return VALUE_ERROR; v = routines[R_ATANH](x); break;
    case M_ERF: v = routines[R_ERF](x); break;
    case M_ERFC: v = routines[R_ERFC](x); break;
    case M_FABS: v = fabs(x); break;
    case M_DEGREES: v = x * (180.0 / 3.141592653589793); break;
    case M_RADIANS: v = x * (3.141592653589793 / 180.0); break;
    case M_FLOOR: v = floor(x); break;
    case M_CEIL: v = ceil(x); break;
    case M_TRUNC: v = trunc(x); break;
    case M_CBRT: v = routines[R_CBRT](x); break;
    case M_SIGN: v = x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : (x == 0.0 ? 0.0 : x)); break;
    default: return PYTHON;
    }
    *out = v;
    return OK;
}

/* Between samples ``j`` and the one after it, for an ``x`` that lies there. */
static double between(double x, const double *xp, const double *fp, int64_t n, int64_t j)
{
    if (j == n - 1) return fp[j];
    if (xp[j] == x) return fp[j];
    double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    double value = slope * (x - xp[j]) + fp[j];
    if (value != value) {
        value = slope * (x - xp[j + 1]) + fp[j + 1];
        if (value != value && fp[j] == fp[j + 1]) value = fp[j];
    }
    return value;
}

/* The last sample at or before an ``x`` that lies within the table; of several at one place the last, also at the start. */
static int64_t sample_before(double x, const double *xp, int64_t n)
{
    int64_t low = 1, high = n;
    if (n <= 4) {
        while (low < n && x >= xp[low]) low++;
    } else {
        while (low < high) {
            int64_t middle = low + ((high - low) >> 1);
            if (x >= xp[middle]) low = middle + 1; else high = middle;
        }
    }
    return low - 1;
}

/* ``numpy.interp`` for one number, as NumPy works it out for a table that rises. */
static double interp(double x, const double *xp, const double *fp, int64_t n)
{
    if (n == 0) return NAN;
    if (n == 1) return fp[0];
    if (x != x) return x;
    if (x > xp[n - 1]) return fp[n - 1];
    if (x < xp[0]) return fp[0];
    return between(x, xp, fp, n, sample_before(x, xp, n));
}

/* The same for many numbers. Those that follow each other often lie between the same two samples, or the next
   two, which are tried before a search: where the samples are in order it would find the same ones. */
static void interp_many(double *out, int64_t apart, const double *x, int64_t further, int64_t count,
                        const double *xp, const double *fp, int64_t n)
{
    /* A table may lie among the values that are given here. */
    int64_t i, j = 0, ordered = n > 4 && n <= 4 * count && apart > 0 && (out >= xp + n || xp > out + (count - 1) * apart);
    for (i = 1; ordered && i < n; i++) ordered = xp[i - 1] <= xp[i];
    for (i = 0; i < count; i++) {
        const double value = x[i * further];
        if (!ordered || !(value >= xp[0] && value <= xp[n - 1])) {
            out[i * apart] = interp(value, xp, fp, n);
            continue;
        }
        if (j + 1 >= n || !(value >= xp[j] && value < xp[j + 1])) {
            if (j + 2 < n && value >= xp[j + 1] && value < xp[j + 2]) j += 1;
            else j = sample_before(value, xp, n);
        }
        out[i * apart] = between(value, xp, fp, n, j);
    }
}

/* ``_slope_inside``, ``_slope_end`` and ``_smooth`` of ``System/Components/Maps.py``: a smooth Map
   along one axis, with the same operations in the same order. */
static double smooth_inside(double before, double after, double h_before, double h_after)
{
    double slope, steepest;
    if (before == 0.0 || after == 0.0 || (before < 0.0) != (after < 0.0)) return 0.0;
    slope = fabs((before * h_after + after * h_before) / (h_before + h_after));
    steepest = 2.0 * (fabs(before) <= fabs(after) ? fabs(before) : fabs(after));
    if (slope > steepest) slope = steepest;
    return before > 0.0 ? slope : -slope;
}

static double smooth_end(double last, double next, double h_last, double h_next)
{
    double share = h_last / (h_last + h_next);
    double slope = last * (1.0 + share) - next * share;
    if (slope == 0.0 || last == 0.0 || (slope < 0.0) != (last < 0.0)) return 0.0;
    if (fabs(slope) > 2.0 * fabs(last)) return 2.0 * last;
    return slope;
}

static double smooth_one(const double *axis, int64_t n, int64_t i, double u, const double *y)
{
    double before = y[0], low = y[1], high = y[2], after = y[3];
    double h = axis[i + 1] - axis[i], rise = (high - low) / h;
    double h_before = h, h_after = h, rise_before = rise, rise_after = rise;
    double slope_low, slope_high, a, b, change, value;
    if (i > 0) {
        h_before = axis[i] - axis[i - 1];
        rise_before = (low - before) / h_before;
    }
    if (i + 2 < n) {
        h_after = axis[i + 2] - axis[i + 1];
        rise_after = (after - high) / h_after;
    }
    if (i > 0) slope_low = smooth_inside(rise_before, rise, h_before, h);
    else if (n > 2) slope_low = smooth_end(rise, rise_after, h, h_after);
    else slope_low = rise;
    if (i + 2 < n) slope_high = smooth_inside(rise, rise_after, h, h_after);
    else if (n > 2) slope_high = smooth_end(rise, rise_before, h, h_before);
    else slope_high = rise;
    a = h * slope_low;
    b = h * slope_high;
    if (u < 0.0) return low + a * u;
    if (u >= 1.0) return high + b * (u - 1.0);
    change = high - low;
    value = low + u * (a + u * ((3.0 * change - 2.0 * a - b) + u * ((a + b) - 2.0 * change)));
    if (value < low && value < high) return low < high ? low : high;
    if (value > low && value > high) return low > high ? low : high;
    return value;
}

/* The last sample of a table at or before ``x``, as ``Trace.value_at`` finds it: no number outside of the
   table, and none for a sample that is none. */
static double prior(double x, const double *xp, const double *fp, int64_t n)
{
    int64_t low = 0, high = n;
    if (n == 0 || !isfinite(x) || !(x >= xp[0] && x <= xp[n - 1])) return NAN;
    while (low < high) {
        int64_t middle = low + ((high - low) >> 1);
        if (x < xp[middle]) high = middle; else low = middle + 1;
    }
    low -= 1;
    if (low < 0) low = 0;
    return isfinite(fp[low]) ? fp[low] : NAN;
}

/* Python's ``x % y``, or ``x // y`` with ``floored``, of two floats that are no zero apart: the remainder
   has the sign of ``y``, and the quotient is rounded down, as ``float_rem`` and ``_float_div_mod`` of
   Python work them out. NumPy's own numbers give the same. */
static double divided(double x, double y, int floored)
{
    double mod = fmod(x, y), div = (x - mod) / y, whole;
    if (mod != 0.0) {
        if ((y < 0.0) != (mod < 0.0)) {
            mod += y;
            div -= 1.0;
        }
    } else {
        mod = copysign(0.0, y);
    }
    if (!floored) return mod;
    if (div == 0.0) return copysign(0.0, x / y);
    whole = floor(div);
    if (div - whole > 0.5) whole += 1.0;
    return whole;
}

/* ``MOD``: bit 0 of ``mode`` asks for the quotient, bit 1 for NumPy's numbers, which divide by zero
   without an error, as ``npy_remainder`` and ``npy_floor_divide`` do. */
static int modulo(double x, double y, int32_t mode, double *out)
{
    if (y == 0.0) {
        if (!(mode & 2)) return ZERO_DIVISION;
        *out = (mode & 1) ? x / y : fmod(x, y);
        return OK;
    }
    *out = divided(x, y, mode & 1);
    return OK;
}

/* The larger or the smaller of two numbers, as NumPy picks it: one that is none wins, and the two bits of
   ``ties`` say whether the first wins against an equal one when it is 0.0 and when it is -0.0. */
static double limit(int larger, double x, double y, int32_t ties)
{
    const int first = x != x || (larger ? x > y : x < y) || (x == y && (ties & (signbit(x) ? 2 : 1)));
    return first ? x : y;
}

/* The sum of numbers that lie ``s`` apart, in NumPy's order: eight partial sums up to 128 numbers, halves above. */
static double pairwise(const double *x, int64_t n, int64_t s)
{
    double r[8], total;
    int64_t i, j, half;
    if (n < 8) {
        total = n > 0 ? x[0] : 0.0;
        for (i = 1; i < n; i++) total = total + x[i * s];
        return total;
    }
    if (n <= 128) {
        for (j = 0; j < 8; j++) r[j] = x[j * s];
        for (i = 8; i < n - n % 8; i += 8)
            for (j = 0; j < 8; j++) r[j] = r[j] + x[(i + j) * s];
        total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) total = total + x[i * s];
        return total;
    }
    half = n / 2;
    half -= half % 8;
    return pairwise(x, half, s) + pairwise(x + half * s, n - half, s);
}

/* ``numpy.linalg.solve`` for up to 12 unknowns: rows changed for the largest pivot, as LAPACK does. */
#define SOLVED 12
static int solve(double *x, const double *matrix, const double *given, int64_t n)
{
    double a[SOLVED][SOLVED], y[SOLVED], kept;
    int64_t i, j, k, row, singular = 0;
    if (n > SOLVED) return PYTHON;
    for (i = 0; i < n; i++) {
        for (j = 0; j < n; j++) a[i][j] = matrix[i * n + j];
        y[i] = given[i];
    }
    for (k = 0; k < n; k++) {
        double best = fabs(a[k][k]);
        row = k;
        for (i = k + 1; i < n; i++)
            if (fabs(a[i][k]) > best) { best = fabs(a[i][k]); row = i; }
        if (row != k) {
            for (j = 0; j < n; j++) { kept = a[k][j]; a[k][j] = a[row][j]; a[row][j] = kept; }
            kept = y[k]; y[k] = y[row]; y[row] = kept;
        }
        if (a[k][k] == 0.0) singular = 1;
        for (i = k + 1; i < n; i++) {
            double factor = a[i][k] / a[k][k];
            a[i][k] = factor;
            for (j = k + 1; j < n; j++) a[i][j] = a[i][j] - factor * a[k][j];
        }
    }
    if (singular) return ERROR;
    for (i = 0; i < n; i++)
        for (j = 0; j < i; j++) y[i] = y[i] - a[i][j] * y[j];
    for (i = n - 1; i >= 0; i--) {
        for (j = i + 1; j < n; j++) y[i] = y[i] - a[i][j] * y[j];
        y[i] = y[i] / a[i][i];
    }
    for (i = 0; i < n; i++) x[i] = y[i];
    return OK;
}

/* Whether block ``k`` would run on the numbers it ran on last: what it gave is then put back. Else it is to run. */
static int unchanged(Model *m, Same *k, double *R, const double *P)
{
    double *memo = k->memo;
    int64_t i, at = 0;
    k->open = 0;
    if (k->rest > 0) { k->rest -= 1; return 0; }
    if (k->stamp == m->turn) {
        for (i = 0; i < k->reads; i++) if (memcmp(memo + i, R + k->read[i], sizeof(double))) goto other;
        for (i = 0; i < k->before; i++) if (memcmp(memo + k->reads + i, P + k->past[i], sizeof(double))) goto other;
        memo += k->reads + k->before;
        for (i = 0; i < k->gives; i++) R[k->give[i]] = memo[i];
        if (k->missed > 0) k->missed -= 4;
        return 1;
    other:
        k->missed += 1;
        if (k->missed >= MISSED) { k->missed = MISSED - 8; k->rest = REST; return 0; }
    }
    for (i = 0; i < k->reads; i++) memo[at++] = R[k->read[i]];
    for (i = 0; i < k->before; i++) memo[at++] = P[k->past[i]];
    /* It holds nothing until the block has come to its end. */
    k->stamp = 0;
    k->open = 1;
    return 0;
}

/* Two numbers at a time, which every processor this is built for does as fast as one. */
typedef double Two __attribute__((vector_size(16), aligned(8), may_alias));

/* ``x = y op z`` for numbers that lie side by side, ``z`` with ``one`` the same for all; 0 where that would
   give other numbers than one after the other, which it does where one of them is read by the next. */
static int beside(int kind, double *x, const double *y, const double *z, int one, int64_t n)
{
    int64_t i = 0;
    if (x == y + 1 || (kind != NEG && (one ? z >= x && z < x + n : x == z + 1))) return 0;
#define PAIRS(op) \
    if (one) { \
        const double same = *z; const Two both = {same, same}; \
        for (; i + 1 < n; i += 2) *(Two *)(x + i) = *(const Two *)(y + i) op both; \
        if (i < n) x[i] = y[i] op same; \
    } else { \
        for (; i + 1 < n; i += 2) *(Two *)(x + i) = *(const Two *)(y + i) op *(const Two *)(z + i); \
        if (i < n) x[i] = y[i] op z[i]; \
    } \
    return 1
    switch (kind) {
    case ADD: PAIRS(+);
    case SUB: PAIRS(-);
    case MUL: PAIRS(*);
    case NDIV: PAIRS(/);
    case NEG:
        for (; i + 1 < n; i += 2) *(Two *)(x + i) = -*(const Two *)(y + i);
        if (i < n) x[i] = -y[i];
        return 1;
    default: return 0;
    }
#undef PAIRS
}

/* Square roots, which come out rounded to the last bit however they are worked out. */
static void roots(double *x, int64_t apart, const double *y, int64_t further, int64_t n)
{
    int64_t i = 0;
    /* Two at a time are read before they are given, so none may be read that the first of them gives. */
    if (apart == further ? x != y + further
                         : apart > 0 && further > 0 && (x > y + (n - 1) * further || y > x + (n - 1) * apart)) {
#if defined(__SSE2__)
        for (; i + 1 < n; i += 2) {
            const __m128d both = _mm_sqrt_pd(_mm_set_pd(y[(i + 1) * further], y[i * further]));
            _mm_storel_pd(x + i * apart, both);
            _mm_storeh_pd(x + (i + 1) * apart, both);
        }
#elif defined(__aarch64__)
        for (; i + 1 < n; i += 2) {
            const float64x2_t both = vsqrtq_f64((float64x2_t){y[i * further], y[(i + 1) * further]});
            x[i * apart] = vgetq_lane_f64(both, 0);
            x[(i + 1) * apart] = vgetq_lane_f64(both, 1);
        }
#endif
    }
    for (; i < n; i++) x[i * apart] = sqrt(y[i * further]);
}

/* Sums as ``fold.py`` leaves them, one operation after the other, each over ``n`` numbers: up to four at a time,
   since each has to wait for its own last sum alone. How many of them were done; 0 for none. */
static int sums(double *R, const int32_t *pc)
{
    const int64_t n = pc[1], apart = pc[4];
    double *x[4], total[4];
    const double *z[4];
    int count = 0, i, j;
    int64_t k;
    while (count < 4) {
        const int32_t *next = pc + 10 * count;
        if ((next[0] != MANY && next[0] != EVERY) || next[5] != ADD || next[1] != n || next[2] != 0 || next[3] != 0
            || next[4] != apart || next[6] != next[7]) break;
        x[count] = R + next[6];
        z[count] = R + next[8];
        count++;
    }
    if (count < 2 || apart < 0) return 0;
    for (i = 0; i < count; i++)
        for (j = 0; j < count; j++)
            if ((i != j && x[i] == x[j]) || (x[i] >= z[j] && x[i] <= z[j] + (n - 1) * apart)) return 0;
    for (i = 0; i < count; i++) total[i] = *x[i];
#define EACH_SUM(some) for (k = 0; k < n; k++) for (i = 0; i < some; i++) total[i] = total[i] + z[i][k * apart]
    if (count == 2) EACH_SUM(2); else if (count == 3) EACH_SUM(3); else EACH_SUM(4);
#undef EACH_SUM
    for (i = 0; i < count; i++) *x[i] = total[i];
    return count;
}

/* Where the table with a number begins: outside of the values, or among them. */
#define TABLE(number) (m->starts[number] >= 0 ? R + m->starts[number] : m->tables[number])

static int execute(double **b, const int32_t *pc);

/* The operations from ``pc`` on up to where the list ends, or with ``one`` that one alone. */
static inline __attribute__((always_inline)) int operations(double **b, const int32_t *pc, const int one)
{
    Model *m = (Model *)b[MODEL];
    double *R = b[VALUES], *P = b[PREVIOUS], *S = b[SECOND];
    int status;
    for (;; pc += 5) {
        const int32_t a = pc[1], c = pc[2], d = pc[3], e = pc[4];
        switch (pc[0]) {
        case HALT: return OK;
        case MOV: R[a] = R[c]; break;
        case ADD: R[a] = R[c] + R[d]; break;
        case SUB: R[a] = R[c] - R[d]; break;
        case MUL: R[a] = R[c] * R[d]; break;
        case DIV: if (R[d] == 0.0) return ZERO_DIVISION; R[a] = R[c] / R[d]; break;
        case NEG: R[a] = -R[c]; break;
        case POW: {
            /* Python's power of two floats, with what it raises. */
            double x = R[c], y = R[d], v = power(x, y);
            if (x < 0.0 && floor(y) != y) return VALUE_ERROR;
            if (x == 0.0 && y < 0.0) return ZERO_DIVISION;
            if (isfinite(x) && isfinite(y) && !isfinite(v)) return OVERFLOW_ERROR;
            R[a] = v;
            break;
        }
        case ROOT:
            /* ``x ** 0.5``: the root, and zero for a negative zero. */
            if (R[c] < 0.0) return VALUE_ERROR;
            R[a] = sqrt(R[c]) + 0.0;
            break;
        case MATH: status = math1(d, R[c], &R[a], 1); if (status) return status; break;
        case MAX2: R[a] = R[d] > R[c] ? R[d] : R[c]; break;
        case MIN2: R[a] = R[d] < R[c] ? R[d] : R[c]; break;
        case ABS: R[a] = fabs(R[c]); break;
        case LT: R[a] = R[c] < R[d]; break;
        case LE: R[a] = R[c] <= R[d]; break;
        case GT: R[a] = R[c] > R[d]; break;
        case GE: R[a] = R[c] >= R[d]; break;
        case EQ: R[a] = R[c] == R[d]; break;
        case NE: R[a] = R[c] != R[d]; break;
        case NOT: R[a] = R[c] == 0.0; break;
        case JMP: pc += 5 * (int64_t)a; break;
        case JZ: if (R[a] == 0.0) pc += 5 * (int64_t)c; break;
        case JNZ: if (R[a] != 0.0) pc += 5 * (int64_t)c; break;
        case FAIL: return a;
        /* An unknown of the trial point, into the values. */
        case TAKE: R[a] = b[X][c]; break;
        /* A row, where the step loop reads it. */
        case GIVE: b[OUT][a] = R[c]; break;
        case ROW: {
            /* The row of an integrated State, as ``collect_residuals`` has it. */
            double dt = b[SCALARS][0], rate = R[e];
            /* Where a point is only made consistent no time passes, and the rows are those of a step of 1. */
            if (dt == 0.0) dt = 1.0;
            if (dt > 0.0) {
                double state = R[c], before = P[d], flux = dt * rate;
                double scale = fabs(state);
                if (fabs(before) > scale) scale = fabs(before);
                if (fabs(flux) > scale) scale = fabs(flux);
                if (1.0 > scale) scale = 1.0;
                b[OUT][a] = ((state - before - flux) / scale) / dt;
            } else {
                b[OUT][a] = rate;
            }
            break;
        }
        case RATE: {
            /* A rate of change: the one that was stored, or the difference over the step.
               ``d`` is where its stored rate lies; its history and which of the two it reads follow it. */
            if (R[d + 2] != 0.0) R[a] = R[d];
            else R[a] = (R[c] - R[d + 1]) / R[m->step];
            break;
        }
        /* What a State was a step ago becomes what it was two steps ago, and what it is now what it was. */
        case SHIFT: S[e] = P[d]; P[d] = R[c]; break;
        case PAST: R[a] = P[c]; break;
        case KEEP: P[a] = R[c]; break;
        case OLDER: R[a] = S[c]; break;
        case SCALAR: R[a] = b[SCALARS][c]; break;
        case HELD: b[HELD_OUT][a] = R[c]; break;
        case CALL: m->calls[a] += 1; status = execute(b, m->code[a]); if (status) return status; break;
        case INTERP: R[a] = interp(R[c], TABLE(d), TABLE(e), m->lengths[d]); break;
        case PRIOR: R[a] = prior(R[c], m->tables[d], m->tables[e], m->lengths[d]); break;
        case MOVE: memmove(R + a, R + c, (size_t)d * sizeof(double)); break;
        case PYSTEP:
            /* What it runs may change a table, so that no block is what it was. */
            m->turn += 1;
            if (m->python == 0 || m->python(a) != 1) return PYTHON;
            break;
        case OUTSIDE: {
            /* A function that runs in Python, called only for inputs that are none of the last ones. */
            Outside *o = m->outside + a;
            int64_t width = o->inputs + o->outputs, found = -1, row, i;
            double *kept;
            for (row = 0; row < OUTSIDE_ROWS && found < 0; row++) {
                /* A row holds these inputs when it is filled and every number is the same. */
                if (o->stamps[row] == 0) continue;
                kept = o->memo + row * width;
                found = row;
                for (i = 0; i < o->inputs; i++)
                    if (!(kept[i] == R[o->in[i]])) { found = -1; break; }
            }
            if (found < 0) {
                /* No row has them: the row used longest ago is filled by Python. */
                found = 0;
                for (row = 1; row < OUTSIDE_ROWS; row++)
                    if (o->stamps[row] < o->stamps[found]) found = row;
                kept = o->memo + found * width;
                for (i = 0; i < o->inputs; i++) kept[i] = R[o->in[i]];
                o->stamps[found] = 0;
                m->turn += 1;
                if (m->python == 0 || m->python(a) != 1) return PYTHON;
                for (i = 0; i < o->outputs; i++) kept[o->inputs + i] = R[o->out[i]];
            } else {
                kept = o->memo + found * width;
                for (i = 0; i < o->outputs; i++) R[o->out[i]] = kept[o->inputs + i];
            }
            o->clock += 1;
            o->stamps[found] = o->clock;
            break;
        }
        case RANGE:
        case RANGE_LOG: {
            /* An input of a Map, as ``Map._point`` takes it: ``d`` is the table of its two limits,
               and ``e`` where it says whether a value beyond them is taken. */
            double value = R[c];
            const double *limits = m->tables[d];
            if (!isfinite(value)) return ERROR;
            if (R[e] == 0.0 && (value < limits[0] || value > limits[1])) return ERROR;
            if (pc[0] == RANGE_LOG) {
                if (value <= 0.0) return ERROR;
                value = log(value);
            }
            R[a] = value;
            break;
        }
        case CELL: {
            /* ``Map._cell``: the cell of the axis ``d`` that the value lies in, and how far into it. */
            const double *axis = m->tables[d];
            int64_t n = m->lengths[d], low = 0, high = n, index;
            double value = R[c];
            while (low < high) {
                int64_t middle = (low + high) / 2;
                if (value < axis[middle]) high = middle; else low = middle + 1;
            }
            index = low - 1;
            if (index < 0) index = 0;
            if (index > n - 2) index = n - 2;
            R[a] = (double)index;
            R[a + 1] = (value - axis[index]) / (axis[index + 1] - axis[index]);
            break;
        }
        case LERP: {
            /* One output of a Map of one input: between the two rows of the table that the cell lies between. */
            const double *table = m->tables[d];
            int64_t width = m->widths[d], index = (int64_t)R[c];
            double u = R[c + 1];
            R[a] = table[index * width + e] * (1.0 - u) + table[(index + 1) * width + e] * u;
            break;
        }
        case SMOOTH: {
            /* One output of a smooth Map, as ``_smooth_point`` of ``System/Components/Maps.py`` works
               it out. As for LERPN, and the axes of the inputs are the tables just before ``d``. */
            const double *table = m->tables[d], *apart = m->tables[d + 1], *cell = R + c;
            int64_t count = m->lengths[d + 1], offset = e, level, counter[16];
            double around[16][4];
            if (count < 1 || count > 16) return PYTHON;
            for (level = 0; level < count; level++) {
                int64_t low = (int64_t)cell[2 * level] - 1;
                if (low < 0) low = 0;
                counter[level] = low;
                offset += low * (int64_t)apart[level];
                around[level][0] = around[level][1] = around[level][2] = around[level][3] = 0.0;
            }
            for (;;) {
                double value = table[offset];
                level = count - 1;
                for (;;) {
                    int64_t i = (int64_t)cell[2 * level], k = counter[level], n = m->lengths[d - count + level];
                    int64_t stride = (int64_t)apart[level], high = i + 2, low;
                    around[level][k - i + 1] = value;
                    if (high > n - 1) high = n - 1;
                    if (k < high) {
                        counter[level] = k + 1;
                        offset += stride;
                        break;
                    }
                    value = smooth_one(m->tables[d - count + level], n, i, cell[2 * level + 1], around[level]);
                    low = i - 1;
                    if (low < 0) low = 0;
                    counter[level] = low;
                    offset -= (high - low) * stride;
                    if (level == 0) {
                        R[a] = value;
                        goto smoothed;
                    }
                    level -= 1;
                }
            }
        smoothed:
            break;
        }
        case LERPN: {
            /* One output of a Map of several inputs, as ``Map._interpolate`` works it out. The cells of
               the inputs lie in a row from ``c``, and the table after ``d`` says how far apart in ``d``
               the numbers of each input lie. */
            const double *table = m->tables[d], *apart = m->tables[d + 1], *cell = R + c;
            int64_t count = m->lengths[d + 1];
            if (count == 2) {
                int64_t rows = (int64_t)apart[0], columns = (int64_t)apart[1];
                const double *at = table + (int64_t)cell[0] * rows + (int64_t)cell[2] * columns + e;
                double u = cell[1], v = cell[3];
                double low = at[0] * (1.0 - v) + at[columns] * v;
                double high = at[rows] * (1.0 - v) + at[rows + columns] * v;
                R[a] = low * (1.0 - u) + high * u;
            } else {
                /* Three inputs or more: the corners of the cell, in the order ``itertools.product`` gives
                   them, in which the last input changes first. */
                double value = 0.0;
                int64_t corner, input;
                if (count < 1 || count > 16) return PYTHON;
                for (corner = 0; corner < ((int64_t)1 << count); corner++) {
                    double weight = 1.0;
                    int64_t index = e;
                    for (input = 0; input < count; input++) {
                        int64_t low = (int64_t)cell[2 * input];
                        double fraction = cell[2 * input + 1];
                        if ((corner >> (count - 1 - input)) & 1) {
                            index += (low + 1) * (int64_t)apart[input];
                            weight = weight * fraction;
                        } else {
                            index += low * (int64_t)apart[input];
                            weight = weight * (1.0 - fraction);
                        }
                    }
                    value = value + table[index] * weight;
                }
                R[a] = value;
            }
            break;
        }
        case CLOSE: {
            /* ``math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12)``. */
            double x = R[c], y = R[d], difference;
            if (x == y) { R[a] = 1.0; break; }
            if (isinf(x) || isinf(y)) { R[a] = 0.0; break; }
            difference = fabs(y - x);
            R[a] = (difference <= fabs(1e-12 * y)) || (difference <= fabs(1e-12 * x)) || (difference <= 1e-12);
            break;
        }
        case SAME:
            if (!unchanged(m, m->blocks + a, R, P)) break;
            if (one) return LEFT_OUT;
            pc += 5 * (int64_t)c;
            break;
        case KEPT: {
            Same *k = m->blocks + a;
            if (k->open) {
                double *given = k->memo + k->reads + k->before;
                for (int64_t i = 0; i < k->gives; i++) given[i] = R[k->give[i]];
                k->open = 0;
                k->stamp = m->turn;
            }
            break;
        }
        case WORK_GET: R[a] = b[WORK][c]; break;
        case WORK_PUT: b[WORK][a] = R[c]; break;
        /* As NumPy works with its own numbers: no error for a division by zero, a root of a
           negative number or a result that is too large. */
        case NDIV: R[a] = R[c] / R[d]; break;
        case NPOW: R[a] = power(R[c], R[d]); break;
        case NMATH: status = math1(d, R[c], &R[a], 0); if (status) return status; break;
        case NMAX2:
        case NMIN2: R[a] = limit(pc[0] == NMAX2, R[c], R[d], e); break;
        /* A function of one number of another library, as SciPy's own code calls it. */
        case SPECIAL: R[a] = ((double (*)(double, int))m->functions[d])(R[c], 0); break;
        case EVERY:
        case MANY: {
            /* The next operation, done ``a`` times: each of its places is so much further every time. */
            const int64_t n = a, sx = c, sy = d, sz = e;
            const int32_t kind = pc[5], number = pc[8];
            double *x = R + pc[6], *y = R + pc[7], *z = R + number;
            int64_t i;
            if (sx == 1 && sy == 1 && kind == MOV && (y >= x + n || x >= y + n)) {
                memcpy(x, y, (size_t)n * sizeof(double));
                pc += 5;
                break;
            }
            if (sx == 1 && sy == 1 && (sz == 1 || sz == 0) && kind <= NDIV && beside(kind, x, y, z, sz == 0, n)) {
                pc += 5;
                break;
            }
            if (!one && kind == ADD && sx == 0 && sy == 0 && x == y && (status = sums(R, pc)) != 0) {
                pc += 10 * status - 5;
                break;
            }
#define EACH(what) for (i = 0; i < n; i++) x[i * sx] = what; break
#define Y y[i * sy]
#define Z z[i * sz]
            switch (kind) {
            case MOV: EACH(Y);
            case ADD: EACH(Y + Z);
            case SUB: EACH(Y - Z);
            case MUL: EACH(Y * Z);
            case NDIV: EACH(Y / Z);
            case NEG: EACH(-Y);
            case ABS: EACH(fabs(Y));
            case LT: EACH(Y < Z);
            case LE: EACH(Y <= Z);
            case GT: EACH(Y > Z);
            case GE: EACH(Y >= Z);
            case EQ: EACH(Y == Z);
            case NE: EACH(Y != Z);
            case NOT: EACH(Y == 0.0);
            case NPOW: EACH(power(Y, Z));
            case ATAN2: EACH(angle(Y, Z));
            case HYPOT: EACH(length(Y, Z));
            case NMAX2: EACH(limit(1, Y, Z, pc[9]));
            case NMIN2: EACH(limit(0, Y, Z, pc[9]));
            case PICK: EACH(Y != 0.0 ? Z : x[i * sx]);
            case INTERP: interp_many(x, sx, y, sy, n, TABLE(number), TABLE(pc[9]), m->lengths[number]); break;
            case NMATH:
                if (number == M_SQRT) { roots(x, sx, y, sy, n); break; }
                for (i = 0; i < n; i++) {
                    status = math1(number, Y, &x[i * sx], 0);
                    if (status) return status;
                }
                break;
            case SHIFT:
                /* The first of its places is no place: the others are what is now, and the two before it. */
                for (i = 0; i < n; i++) {
                    S[pc[9] + i * sz] = P[number + i * sz];
                    P[number + i * sz] = Y;
                }
                break;
            case PAST: for (i = 0; i < n; i++) x[i * sx] = P[pc[7] + i * sy]; break;
            default: return PYTHON;
            }
#undef EACH
#undef Y
#undef Z
            pc += 5;
            break;
        }
        /* One number in place of what there was, where a test holds. */
        case PICK: if (R[c] != 0.0) R[a] = R[d]; break;
        case ATAN2: R[a] = angle(R[c], R[d]); break;
        case HYPOT: R[a] = length(R[c], R[d]); break;
        case MOD: status = modulo(R[c], R[d], e, &R[a]); if (status) return status; break;
        case SUM: R[a] = pairwise(R + c, d, e); break;
        case RUN: {
            double total = R[c];
            int64_t i;
            for (i = 1; i < d; i++) total = total + R[c + i * e];
            R[a] = total;
            break;
        }
        case SOLVE: status = solve(R + a, R + c, R + d, e); if (status) return status; break;
        case FETCH: {
            /* A row of a table, by a number that the operations worked out; one below zero counts from the end. */
            int64_t n = m->lengths[d], width = m->widths[d], index;
            if (!(R[c] >= -(double)n && R[c] < (double)n)) return INDEX_ERROR;
            index = (int64_t)R[c];
            if (index < 0) index += n;
            memmove(R + a, TABLE(d) + index * width, (size_t)width * sizeof(double));
            break;
        }
        case LOAD: memcpy(R + a, TABLE(d) + c, (size_t)e * sizeof(double)); break;
        case PUT: {
            /* A number into one of ``e`` places by a number that the operations worked out. */
            int64_t index;
            if (!(R[c] >= -(double)e && R[c] < (double)e)) return INDEX_ERROR;
            index = (int64_t)R[c];
            R[a + (index < 0 ? index + e : index)] = R[d];
            break;
        }
        case SEARCH: {
            /* ``numpy.searchsorted`` for one number, on its left, or on its right where ``e`` says so. */
            const double *table = TABLE(d), value = R[c];
            int64_t low = 0, high = m->lengths[d];
            while (low < high) {
                int64_t middle = low + ((high - low) >> 1);
                double item = table[middle];
                int before = e ? (item <= value || value != value) : (item < value || (value != value && item == item));
                if (before) low = middle + 1; else high = middle;
            }
            R[a] = (double)low;
            break;
        }
        default: return PYTHON;
        }
        if (one) return OK;
    }
}

static int execute(double **b, const int32_t *pc) { return operations(b, pc, 0); }

/* ---- Derivatives ----------------------------------------------------------------------------

   ``derive`` runs a list of operations as ``execute`` does, to the same numbers, and carries
   along how each number changes with ``lanes`` directions at once: forward derivatives, exact
   to rounding where every operation on the way is one whose derivative is known. Where one is
   not, as a function that runs in Python, it stops with ``PYTHON`` and the caller takes
   differences instead. ``t`` holds the derivatives of the values, of what they were one and two
   steps ago, of the unknowns, of the rows and of the work, ``lanes`` numbers for each. */

enum { TAN_VALUES, TAN_PREVIOUS, TAN_SECOND, TAN_X, TAN_OUT, TAN_WORK };

/* d f(x) / dx of a function of ``MATH`` at ``x``, where it gave ``v``; 0 where it is flat. */
static double slope1(int which, double x, double v)
{
    switch (which) {
    case M_SQRT: return 0.5 / v;
    case M_EXP: return v;
    case M_EXPM1: return v + 1.0;
    case M_LOG: return 1.0 / x;
    case M_LOG10: return 1.0 / (x * 2.302585092994046);
    case M_LOG2: return 1.0 / (x * 0.6931471805599453);
    case M_LOG1P: return 1.0 / (1.0 + x);
    case M_SIN: return cos(x);
    case M_COS: return -sin(x);
    case M_TAN: return 1.0 + v * v;
    case M_ASIN: return 1.0 / sqrt(1.0 - x * x);
    case M_ACOS: return -1.0 / sqrt(1.0 - x * x);
    case M_ATAN: return 1.0 / (1.0 + x * x);
    case M_SINH: return cosh(x);
    case M_COSH: return sinh(x);
    case M_TANH: return 1.0 - v * v;
    case M_ASINH: return 1.0 / sqrt(x * x + 1.0);
    case M_ACOSH: return 1.0 / sqrt(x * x - 1.0);
    case M_ATANH: return 1.0 / (1.0 - x * x);
    case M_ERF: return 1.1283791670955126 * exp(-x * x);
    case M_ERFC: return -1.1283791670955126 * exp(-x * x);
    case M_FABS: return x > 0.0 ? 1.0 : (x < 0.0 ? -1.0 : 0.0);
    case M_DEGREES: return 180.0 / 3.141592653589793;
    case M_RADIANS: return 3.141592653589793 / 180.0;
    case M_CBRT: return 1.0 / (3.0 * v * v);
    default: return 0.0;   /* floor, ceil, trunc and sign */
    }
}

/* The slope of ``interp`` at ``x``: that of the piece ``x`` lies on, from its left end, and 0 beyond the table. */
static double interp_slope(double x, const double *xp, const double *fp, int64_t n)
{
    if (x != x || n < 2 || x <= xp[0] || x >= xp[n - 1]) return 0.0;
    int64_t low = 0, high = n;
    while (low < high) {
        int64_t middle = low + ((high - low) >> 1);
        if (x >= xp[middle]) low = middle + 1; else high = middle;
    }
    int64_t j = low - 1;
    if (j >= n - 1) return 0.0;
    return (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
}

#define LANES(buffer, place) (t[buffer] + (int64_t)(place) * L)
/* ta = ka * tc + kd * td, lane by lane; ``ta`` may be ``tc`` or ``td``. */
static void combine(double *ta, double kc, const double *tc, double kd, const double *td, int64_t L)
{
    int64_t k;
    if (td == 0) { for (k = 0; k < L; k++) ta[k] = kc * tc[k]; return; }
    for (k = 0; k < L; k++) ta[k] = kc * tc[k] + kd * td[k];
}
static void copy_lanes(double *ta, const double *tc, int64_t L)
{
    if (ta != tc) memmove(ta, tc, (size_t)L * sizeof(double));
}
static void zero_lanes(double *ta, int64_t L) { memset(ta, 0, (size_t)L * sizeof(double)); }

static int derive(double **b, const int32_t *pc, double **t, int64_t L)
{
    Model *m = (Model *)b[MODEL];
    double *R = b[VALUES], *P = b[PREVIOUS], *S = b[SECOND];
    int status;
    for (;; pc += 5) {
        const int32_t a = pc[1], c = pc[2], d = pc[3], e = pc[4];
        double *ta = LANES(TAN_VALUES, a), *tc = LANES(TAN_VALUES, c), *td = LANES(TAN_VALUES, d);
        switch (pc[0]) {
        case HALT: return OK;
        case MOV: copy_lanes(ta, tc, L); R[a] = R[c]; break;
        case ADD: combine(ta, 1.0, tc, 1.0, td, L); R[a] = R[c] + R[d]; break;
        case SUB: combine(ta, 1.0, tc, -1.0, td, L); R[a] = R[c] - R[d]; break;
        case MUL: { double x = R[c], y = R[d]; combine(ta, y, tc, x, td, L); R[a] = x * y; break; }
        case DIV: {
            double x = R[c], y = R[d], v;
            if (y == 0.0) return ZERO_DIVISION;
            v = x / y;
            combine(ta, 1.0 / y, tc, -v / y, td, L);
            R[a] = v;
            break;
        }
        case NEG: combine(ta, -1.0, tc, 0.0, 0, L); R[a] = -R[c]; break;
        case POW:
        case NPOW: {
            double x = R[c], y = R[d], v = power(x, y);
            if (pc[0] == POW) {
                if (x < 0.0 && floor(y) != y) return VALUE_ERROR;
                if (x == 0.0 && y < 0.0) return ZERO_DIVISION;
                if (isfinite(x) && isfinite(y) && !isfinite(v)) return OVERFLOW_ERROR;
            }
            if (x < 0.0) {
                /* A negative number to a power that changes has no real derivative: differences say so. */
                int64_t k;
                for (k = 0; k < L; k++) if (td[k] != 0.0) return PYTHON;
            }
            combine(ta, y == 0.0 ? 0.0 : y * power(x, y - 1.0), tc, x > 0.0 ? v * log(x) : 0.0, td, L);
            R[a] = v;
            break;
        }
        case ROOT: {
            double v;
            if (R[c] < 0.0) return VALUE_ERROR;
            v = sqrt(R[c]) + 0.0;
            /* Not differentiable at zero: differences are taken there. */
            if (v == 0.0) return PYTHON;
            combine(ta, 0.5 / v, tc, 0.0, 0, L);
            R[a] = v;
            break;
        }
        case MATH:
        case NMATH: {
            double x = R[c], v;
            status = math1(d, x, &v, pc[0] == MATH);
            if (status) return status;
            double k = slope1(d, x, v);
            if (!isfinite(k)) return PYTHON;
            combine(ta, k, tc, 0.0, 0, L);
            R[a] = v;
            break;
        }
        /* Where the two are equal, the slope is the one of either side: differences are taken there,
           as at a corner of a table and at zero of ``abs``. */
        case MAX2: if (R[d] == R[c]) return PYTHON; if (R[d] > R[c]) { copy_lanes(ta, td, L); R[a] = R[d]; } else { copy_lanes(ta, tc, L); R[a] = R[c]; } break;
        case MIN2: if (R[d] == R[c]) return PYTHON; if (R[d] < R[c]) { copy_lanes(ta, td, L); R[a] = R[d]; } else { copy_lanes(ta, tc, L); R[a] = R[c]; } break;
        case NMAX2: if (R[d] == R[c]) return PYTHON; if (R[c] != R[c] || R[c] >= R[d]) { copy_lanes(ta, tc, L); R[a] = R[c]; } else { copy_lanes(ta, td, L); R[a] = R[d]; } break;
        case NMIN2: if (R[d] == R[c]) return PYTHON; if (R[c] != R[c] || R[c] <= R[d]) { copy_lanes(ta, tc, L); R[a] = R[c]; } else { copy_lanes(ta, td, L); R[a] = R[d]; } break;
        case ABS: { double x = R[c]; if (x == 0.0) return PYTHON; combine(ta, x > 0.0 ? 1.0 : -1.0, tc, 0.0, 0, L); R[a] = fabs(x); break; }
        /* What a comparison gives does not change with a small step. */
        case LT: zero_lanes(ta, L); R[a] = R[c] < R[d]; break;
        case LE: zero_lanes(ta, L); R[a] = R[c] <= R[d]; break;
        case GT: zero_lanes(ta, L); R[a] = R[c] > R[d]; break;
        case GE: zero_lanes(ta, L); R[a] = R[c] >= R[d]; break;
        case EQ: zero_lanes(ta, L); R[a] = R[c] == R[d]; break;
        case NE: zero_lanes(ta, L); R[a] = R[c] != R[d]; break;
        case NOT: zero_lanes(ta, L); R[a] = R[c] == 0.0; break;
        case JMP: pc += 5 * (int64_t)a; break;
        case JZ: if (R[a] == 0.0) pc += 5 * (int64_t)c; break;
        case JNZ: if (R[a] != 0.0) pc += 5 * (int64_t)c; break;
        case FAIL: return a;
        case TAKE: copy_lanes(ta, LANES(TAN_X, c), L); R[a] = b[X][c]; break;
        case GIVE: copy_lanes(LANES(TAN_OUT, a), tc, L); b[OUT][a] = R[c]; break;
        case ROW: {
            double dt = b[SCALARS][0], rate = R[e];
            double *out = LANES(TAN_OUT, a), *te = LANES(TAN_VALUES, e);
            int64_t k;
            if (dt == 0.0) dt = 1.0;
            if (dt > 0.0) {
                double state = R[c], before = P[d], flux = dt * rate;
                double *tb = LANES(TAN_PREVIOUS, d);
                /* The scale is the largest of the four, and changes as the one that is largest. */
                double scale = fabs(state), sign = state > 0.0 ? 1.0 : (state < 0.0 ? -1.0 : 0.0);
                int largest = 0;
                if (fabs(before) > scale) { scale = fabs(before); largest = 1; sign = before > 0.0 ? 1.0 : -1.0; }
                if (fabs(flux) > scale) { scale = fabs(flux); largest = 2; sign = flux > 0.0 ? 1.0 : -1.0; }
                if (1.0 > scale) { scale = 1.0; largest = 3; }
                if ((largest != 0 && fabs(state) == scale) || (largest != 1 && fabs(before) == scale)
                        || (largest != 2 && fabs(flux) == scale) || (largest != 3 && scale == 1.0))
                    return PYTHON;
                double row = (state - before - flux) / scale;
                for (k = 0; k < L; k++) {
                    double change = tc[k] - tb[k] - dt * te[k];
                    double grows = largest == 0 ? sign * tc[k] : largest == 1 ? sign * tb[k]
                                 : largest == 2 ? sign * dt * te[k] : 0.0;
                    out[k] = ((change - row * grows) / scale) / dt;
                }
                b[OUT][a] = row / dt;
            } else {
                copy_lanes(out, te, L);
                b[OUT][a] = rate;
            }
            break;
        }
        case RATE: {
            if (R[d + 2] != 0.0) { copy_lanes(ta, td, L); R[a] = R[d]; }
            else {
                double step = R[m->step], v = (R[c] - R[d + 1]) / step;
                double *t1 = LANES(TAN_VALUES, d + 1), *ts = LANES(TAN_VALUES, m->step);
                int64_t k;
                for (k = 0; k < L; k++) ta[k] = (tc[k] - t1[k] - v * ts[k]) / step;
                R[a] = v;
            }
            break;
        }
        case SHIFT:
            copy_lanes(LANES(TAN_SECOND, e), LANES(TAN_PREVIOUS, d), L);
            copy_lanes(LANES(TAN_PREVIOUS, d), tc, L);
            S[e] = P[d]; P[d] = R[c];
            break;
        case PAST: copy_lanes(ta, LANES(TAN_PREVIOUS, c), L); R[a] = P[c]; break;
        case KEEP: copy_lanes(LANES(TAN_PREVIOUS, a), tc, L); P[a] = R[c]; break;
        case OLDER: copy_lanes(ta, LANES(TAN_SECOND, c), L); R[a] = S[c]; break;
        case SCALAR: zero_lanes(ta, L); R[a] = b[SCALARS][c]; break;
        case HELD: b[HELD_OUT][a] = R[c]; break;
        case CALL: m->calls[a] += 1; status = derive(b, m->code[a], t, L); if (status) return status; break;
        case INTERP: {
            double x = R[c];
            const double *xp = m->tables[d];
            int64_t n = m->lengths[d], i;
            for (i = 0; i < n; i++) if (xp[i] == x) return PYTHON;
            double k = interp_slope(x, m->tables[d], m->tables[e], m->lengths[d]);
            combine(ta, k, tc, 0.0, 0, L);
            R[a] = interp(x, m->tables[d], m->tables[e], m->lengths[d]);
            break;
        }
        case MOVE:
            memmove(t[TAN_VALUES] + (int64_t)a * L, t[TAN_VALUES] + (int64_t)c * L, (size_t)d * (size_t)L * sizeof(double));
            memmove(R + a, R + c, (size_t)d * sizeof(double));
            break;
        case RANGE:
        case RANGE_LOG: {
            double value = R[c];
            const double *limits = m->tables[d];
            if (!isfinite(value)) return ERROR;
            if (R[e] == 0.0 && (value < limits[0] || value > limits[1])) return ERROR;
            if (pc[0] == RANGE_LOG) {
                if (value <= 0.0) return ERROR;
                combine(ta, 1.0 / value, tc, 0.0, 0, L);
                value = log(value);
            } else {
                copy_lanes(ta, tc, L);
            }
            R[a] = value;
            break;
        }
        case CELL: {
            const double *axis = m->tables[d];
            int64_t n = m->lengths[d], low = 0, high = n, index;
            double value = R[c];
            while (low < high) {
                int64_t middle = (low + high) / 2;
                if (value < axis[middle]) high = middle; else low = middle + 1;
            }
            index = low - 1;
            if (index < 0) index = 0;
            if (index > n - 2) index = n - 2;
            double width = axis[index + 1] - axis[index];
            if (value == axis[index] || value == axis[index + 1]) return PYTHON;
            combine(LANES(TAN_VALUES, a + 1), 1.0 / width, tc, 0.0, 0, L);
            zero_lanes(ta, L);
            R[a] = (double)index;
            R[a + 1] = (value - axis[index]) / width;
            break;
        }
        case LERP: {
            const double *table = m->tables[d];
            int64_t width = m->widths[d], index = (int64_t)R[c];
            double u = R[c + 1], low = table[index * width + e], high = table[(index + 1) * width + e];
            combine(ta, high - low, LANES(TAN_VALUES, c + 1), 0.0, 0, L);
            R[a] = low * (1.0 - u) + high * u;
            break;
        }
        case LERPN: {
            const double *table = m->tables[d], *apart = m->tables[d + 1], *cell = R + c;
            int64_t count = m->lengths[d + 1], k;
            double value = 0.0;
            if (count < 1 || count > 16) return PYTHON;
            if (count == 2) {
                int64_t rows = (int64_t)apart[0], columns = (int64_t)apart[1];
                const double *at = table + (int64_t)cell[0] * rows + (int64_t)cell[2] * columns + e;
                double u = cell[1], v = cell[3];
                double low = at[0] * (1.0 - v) + at[columns] * v;
                double high = at[rows] * (1.0 - v) + at[rows + columns] * v;
                double ku = high - low;
                double kv = (1.0 - u) * (at[columns] - at[0]) + u * (at[rows + columns] - at[rows]);
                double *tu = LANES(TAN_VALUES, c + 1), *tv = LANES(TAN_VALUES, c + 3);
                for (k = 0; k < L; k++) ta[k] = ku * tu[k] + kv * tv[k];
                R[a] = low * (1.0 - u) + high * u;
            } else {
                double slopes[16] = {0.0};
                int64_t corner, input, other;
                for (corner = 0; corner < ((int64_t)1 << count); corner++) {
                    double weight = 1.0, factors[16];
                    int64_t index = e;
                    for (input = 0; input < count; input++) {
                        int64_t low = (int64_t)cell[2 * input];
                        double fraction = cell[2 * input + 1];
                        if ((corner >> (count - 1 - input)) & 1) {
                            index += (low + 1) * (int64_t)apart[input];
                            weight = weight * fraction;
                            factors[input] = fraction;
                        } else {
                            index += low * (int64_t)apart[input];
                            weight = weight * (1.0 - fraction);
                            factors[input] = 1.0 - fraction;
                        }
                    }
                    value = value + table[index] * weight;
                    for (input = 0; input < count; input++) {
                        double rest = ((corner >> (count - 1 - input)) & 1) ? 1.0 : -1.0;
                        for (other = 0; other < count; other++)
                            if (other != input) rest *= factors[other];
                        slopes[input] += table[index] * rest;
                    }
                }
                for (k = 0; k < L; k++) {
                    double total = 0.0;
                    for (input = 0; input < count; input++) total += slopes[input] * t[TAN_VALUES][(int64_t)(c + 2 * input + 1) * L + k];
                    ta[k] = total;
                }
                R[a] = value;
            }
            break;
        }
        case CLOSE: {
            double x = R[c], y = R[d], difference;
            zero_lanes(ta, L);
            if (x == y) { R[a] = 1.0; break; }
            if (isinf(x) || isinf(y)) { R[a] = 0.0; break; }
            difference = fabs(y - x);
            R[a] = (difference <= fabs(1e-12 * y)) || (difference <= fabs(1e-12 * x)) || (difference <= 1e-12);
            break;
        }
        case WORK_GET: copy_lanes(ta, LANES(TAN_WORK, c), L); R[a] = b[WORK][c]; break;
        case WORK_PUT: copy_lanes(LANES(TAN_WORK, a), tc, L); b[WORK][a] = R[c]; break;
        case NDIV: { double x = R[c], y = R[d], v = x / y; combine(ta, 1.0 / y, tc, -v / y, td, L); R[a] = v; break; }
        case MOD: {
            /* The remainder moves as x does, and against y as often as y goes into x; the quotient keeps still. */
            double x = R[c], y = R[d], v, q = 0.0;
            status = modulo(x, y, e, &v);
            if (status) return status;
            if (!(e & 1) && y != 0.0) q = divided(x, y, 1);
            if (e & 1) zero_lanes(ta, L); else combine(ta, 1.0, tc, -q, td, L);
            R[a] = v;
            break;
        }
        /* Every operation is run for its derivatives. */
        case SAME: case KEPT: break;
        case EVERY: {
            /* Operations that ``fold.py`` found to repeat: each as it was before. MANY is left to differences. */
            int32_t one[10] = {pc[5], 0, 0, 0, pc[9], HALT};
            for (int64_t i = 0; i < a; i++) {
                one[1] = (int32_t)(pc[6] + i * c);
                one[2] = (int32_t)(pc[7] + i * d);
                one[3] = (int32_t)(pc[8] + i * e);
                status = derive(b, one, t, L);
                if (status) return status;
            }
            pc += 5;
            break;
        }
        /* A function of Python, of another library, or of the step loop: its derivative is not known here. */
        default: return PYTHON;
        }
    }
}
#undef LANES

FF_API int ready_derive(double **b, int64_t which, double **t, int64_t lanes)
{
    Model *m = (Model *)b[MODEL];
    m->calls[which] += 1;
    return derive(b, m->code[which], t, lanes);
}

/* The functions the step loop calls by name, for whatever model the buffers are of. */
extern int (*loop_plain)(double **), (*loop_commands)(double **), (*loop_accept)(double **);
extern int (*loop_predict)(double **), (*loop_derive)(double **);
extern int (*loop_outputs)(double **), (*loop_record)(double **), (*loop_formula)(double **);
extern int (*loop_restart)(double **);
extern int (*loop_inputs)(double **), (*loop_asks)(double **), (*loop_instant)(double **), (*loop_kept)(double **);
extern int (*loop_sensing)(double **), (*loop_probe)(double **), (*loop_onward)(double **);
extern int loop_run(double **), loop_attempt(double **), loop_settle(double **), loop_staged(double **);
FF_API extern void *loop_lapack_dgetrf, *loop_lapack_dgetrs;

static int called(double **b, int which)
{
    Model *m = (Model *)b[MODEL];
    if (m->fast[which]) return m->fast[which](b);
    return m->called[which] ? execute(b, m->called[which]) : OK;
}

/* List ``which``: its machine code where there is some, else its operations. */
static int list(double **b, int64_t which)
{
    Model *m = (Model *)b[MODEL];
    if (which < m->natives && m->native[which]) return m->native[which](b);
    return execute(b, m->code[which]);
}

/* One operation, as ``execute`` does it: machine code that is made from the lists hands over those it does not write out. */
FF_API int ready_one(double **b, const int32_t *pc) { return operations(b, pc, 1); }

static int model_plain(double **b) { return called(b, 0); }
static int model_commands(double **b) { return called(b, 1); }
static int model_accept(double **b) { return called(b, 2); }
static int model_predict(double **b) { return called(b, 3); }
static int model_derive(double **b) { return called(b, 4); }
static int model_outputs(double **b) { return called(b, 5); }
static int model_record(double **b) { return called(b, 6); }
static int model_formula(double **b) { return called(b, 7); }
static int model_restart(double **b) { return called(b, 8); }
static int model_inputs(double **b) { return called(b, 9); }
static int model_asks(double **b) { return called(b, 10); }
static int model_instant(double **b) { return called(b, 11); }
static int model_kept(double **b) { return called(b, 12); }
static int model_sensing(double **b) { return called(b, 13); }
static int model_probe(double **b) { return called(b, 14); }
static int model_onward(double **b);

/* The C library's logarithm, by the name the step loop calls it by. */
double fullflow_log(double x) { return log(x); }
/* And its power, which the steps by stages call: the routine Python's floats call. */
double fullflow_pow(double x, double y) { return pow(x, y); }

FF_API void ready_link(void)
{
    loop_plain = model_plain;
    loop_commands = model_commands;
    loop_accept = model_accept;
    loop_predict = model_predict;
    loop_derive = model_derive;
    loop_outputs = model_outputs;
    loop_record = model_record;
    loop_formula = model_formula;
    loop_restart = model_restart;
    loop_inputs = model_inputs;
    loop_asks = model_asks;
    loop_instant = model_instant;
    loop_kept = model_kept;
    loop_sensing = model_sensing;
    loop_probe = model_probe;
    loop_onward = model_onward;
}

/* Python may have changed a table since the library ran last. */
static void new_turn(double **b) { ((Model *)b[MODEL])->turn += 1; }

FF_API int ready_call(double **b, int64_t which)
{
    Model *m = (Model *)b[MODEL];
    new_turn(b);
    m->calls[which] += 1;
    return list(b, which);
}
FF_API int ready_run(double **b) { new_turn(b); return loop_run(b); }
FF_API int ready_attempt(double **b) { new_turn(b); return loop_attempt(b); }
FF_API int ready_settle(double **b) { new_turn(b); return loop_settle(b); }
FF_API int ready_staged(double **b) { new_turn(b); return loop_staged(b); }
FF_API void ready_lapack(void *factor, void *solve)
{
    loop_lapack_dgetrf = factor;
    loop_lapack_dgetrs = solve;
}

#include "director.c"

FF_API int64_t ready_model_size(void) { return (int64_t)sizeof(Model); }

/* Which operations and which numbers of a model this library knows: ``ready/ops.py`` has the same number.
   One more with every change to either, so that a library built before it is not taken for this one. */
FF_API int64_t ready_version(void) { return 30; }
