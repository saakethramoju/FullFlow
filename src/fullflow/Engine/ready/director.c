/* One step that is no plain one, taken on the buffers without Python.

   This is ``Switching.step`` of ``Solvers/transient/switching.py`` for the steps
   that come most often: one that ends where a controller samples or a table has
   a corner. Every
   decision and every number is the one that file takes. A step this does not
   take, as one in which a switch is found, is put back as it was and gives 0:
   Python's ``Switching.step`` then takes it.

   The matrices that file keeps for each set of commands are kept here, so that
   both take the same one whoever took the steps before. */

#include <stdlib.h>

/* Places in ``D``, the whole numbers a model is told with. ``ready/lane.py`` fills them by these names. */
enum {
    D_N, D_M, D_CLOCK, D_H, D_FULL, D_EVENTS, D_SAMPLED, D_MODES, D_CHAINS, D_BASES, D_PROBE, D_COMMIT, D_RECORD,
    D_COMMANDS, D_INPUTS, D_SAMPLING, D_RESTART, D_FORMULA, D_DERIVE, D_ASKS, D_RESTARTS, D_SECONDS, D_FIXED,
    D_CONTROLS, D_HOLDS_STEP, D_RECORDS, D_HISTORIES, D_PLAIN, D_ROW_WIDTH, D_STORED_VALUES, D_STORED_PREVIOUS,
    D_STORED_SECOND, W_INPUTS, W_FLAGS, W_PRIOR, W_LAST, W_OLDEST, W_CONTROLS, W_START, W_X, W_TRIAL, W_GUESS,
    W_FINE, W_RESIDUAL, W_ROW, W_MODEL, W_MODEL_STOP, D_VALUES, D_PREVIOUS, D_SECOND, T_UNKNOWNS, T_CONTROLS,
    T_CONTROL_SAMPLED, T_MODES, T_CHAIN_KNOWN, T_CHAIN_BASE, T_PROBE_SLOTS, T_RESTART_INTO, T_RESTART_FROM,
    T_SECOND, T_FIXED, T_EVENT_COMMANDS, T_EVENT_INPUTS, T_EVENT_SIZES, T_EVENT_GUARDS, T_ASK_TIMES, T_ASK_INPUTS,
    T_ASK_CHANGES, T_SAMPLE_HELD, T_RECORDS, T_STORED_VALUES, T_STORED_PREVIOUS, T_STORED_SECOND, D_MEMORY_TIME,
    D_CONTROLS_SIZE, D_STEPS, T_STEPS, D_SENSING, T_LAWS, T_LAW_PLACES,
    D_LOOKS, W_LOWER, W_UPPER, D_MEMORIES, T_LAW_MEMORY,
    /* Of a model in which unknowns are solved for where the network is made consistent. */
    D_SETTLER, D_REFERENCES, D_PAIRS, W_BASE, W_SETTLE, W_SETTLE_RESIDUAL, D_SETTLE_M, W_SETTLE_KEPT,
    W_SETTLE_KEPT_STOP, T_SET, D_LAST_SETTLE, D_HELD_ROWS, T_PAIR_ROWS, T_PAIR_COLUMNS,
    /* In which derivative the command of each sampled controller is first felt; see ``leads.py``. */
    T_FELT,
    /* The evaluations that a new matrix of a step costs; 0 where a matrix is never made anew for being slow. */
    D_MATRIX_COST,
    /* For each rate, the first one of its vector. */
    T_CHAIN_WHOLE,
    /* For each sampled controller, where what says whether it is on was measured, or -1. */
    T_LAW_ACTIVE,
};

/* Places in ``F``, the numbers of one step: what it is given, then what it leaves. */
enum {
    F_T, F_T_FINAL, F_NOMINAL, F_RTOL, F_RETRY_FLOOR, F_SHORTEST, F_UNFINISHED, F_EVENTS_IN_INTERVAL, F_HAS_GUARDS,
    F_STEP_NOMINAL, F_RATES_ON, F_RATE_NOMINAL, F_PROBE_FRACTION, F_W0, F_W1, F_W2, F_BREAKPOINTS,
    F_STARTS, F_SAMPLES = 32, F_RIGHT_LIMITS = 128,
    F_TIME = 160, F_DT, F_CALLS, F_BUILDS, F_ITERATIONS, F_LOCALIZED, F_SETTLED, F_RESET, F_UNFINISHED_OUT,
    F_EVENTS_OUT, F_ATTEMPTS, F_RESIDUAL_CALLS, F_BUILDS_TOTAL, F_SOLVED, F_SETTLES, F_WHY, F_GUARDS_KEPT, F_SAMPLE_TAKEN,
    F_SETTLE_CALLS, F_SETTLE_ERROR, F_SETTLE_WORST, F_COMMANDS_BEFORE = 192, F_SIZE = 224,
};

/* The sampled controllers that a model may have, each number of a command being one. */
#define CONTROLLERS 32

/* Positions in the arrays the step loop shares, as ``stepping.py`` has them. */
enum { HAS_PRIOR, HAS_LAST, HAS_LAST_DT, HAS_LAST_TIME, CONTROLS, HAS_OLDER, RECOVERY, FULL_HISTORY };
enum { TR_NEW, TR_DT, TR_RTOL, TR_MODE, TR_STATUS, TR_CALLS, TR_BUILDS, TR_ITERATIONS, TR_WHY, TR_OVER, TR_FIRST,
       TR_FINE, TR_SHORTER };
/* And in the numbers of one consistency solve. */
enum { S_RTOL, S_STATUS, S_CALLS, S_BUILDS, S_ERROR, S_ITERATED, S_WHY };

#define ORDINARY 0.7
/* As in ``onward``, how often the rates are changed at most and how many are worked out. */
#define CLOSE 1.0e-5
#define AHEAD (1.0 / 4096.0)
#define DEEP_AHEAD (1.0 / 128.0)
#define ROUNDS 12
#define DEEP_ROUNDS 6
/* After FEW rounds of ``deeper`` the rates are taken to NEARLY times ``close``, after the last to CLOSE, and never to more; see ``onward.py``. */
#define FEW 3
#define NEARLY 10.0
#define SETTLED 1.0e-2
#define BEFORE 1.0e-3
#define NEARER 0.5
#define FARTHER 4.0
#define FARTHEST (1.0 / 32.0)
#define ROUNDED (2.0 * 2.220446049250313e-16)
#define RATES 64
/* As in ``onward``: at how many points just after it the model shows how it is rounded, how far apart they are
   against the step, and how much of that counts. */
#define NEAR_POINTS 5
#define NEAR_BY (FARTHEST / 8.0)
#define COARSE 16777216.0
#define ROUGHER 16.0
/* What a quantity is rounded by, as ``Onward._solved`` counts it: by its own size, or by what was found of it. */
#define ROUNDED_OF(quantity, rough) fmax(16.0 * ROUNDED * fabs(quantity), ROUGHER * (rough))
#define SHORTEST_DIFFERENCE 1.0e-6
#define RATE_TOLERANCE 1e-10    /* ``rates._RATE_TOLERANCE`` */
#define RESOLUTION (64.0 * 2.220446049250313e-16)
/* How far the rate that a step left may be from the one that the model goes on with, as a share of it, where a
   sample that moves nothing keeps it; see ``straight_on``. */
#define KEPT_WITHIN 1.0e-2
#define OF_VECTOR 1.0e-12
#define MISSES 16
/* And how far an unknown may be off its way where the model is looked at ahead for that, as a share of the way. */
#define LOOKED_WITHIN 1.0e-1

/* A kept matrix, with how many hold it: its set of commands, a look ahead, and a step that
   may still put back what the matrix took the place of. It goes when the last lets go. */
typedef struct Block { int64_t held; } Block;

typedef struct Kept {
    struct Kept *next;
    uint64_t hash;
    double *key;        /* which matrix it is, and the commands it was made under */
    double *data;       /* the arrays of the matrix, side by side as the step loop holds them */
    struct Kept *older, *newer;     /* the ones kept or recalled last before it, and next after it */
} Kept;

/* What ``onward.c`` knows of a model in which unknowns are solved for, by the names of ``Onward``, and room. */
typedef struct Whole {
    int64_t n, m, count, *own;
    int there, depth, turned, any_free;
    double at;                                  /* the time of the last sample it was worked out for */
    char *free;
    double *room, *inverse, *both, *changes, *settle, *reads, *follow[2], *direct, *moves, *bends, *shifts[2], *seen, *noise;
    double *rough, *round;                      /* what rounding leaves of each quantity, and of that of each rate now */
    double *way, *bend, *turn, *allowed, *point, *x, *begun, *goes_on, *bent_on, *turning, *start, *ahead, *off, *scale;
    double *other, *largest, *shown, *close, *size, *held, *rows, *places, *quantities, *by, *bent;
} Whole;

typedef struct {
    int64_t values, previous, second, span, n, controls, keys, history;
    double *start[3], *saved[3], *probed[3];    /* the three buffers: as the step began, as its attempt began, as a probe began */
    double *run[3];                             /* and as a run of plain steps began, in ``ready_go`` */
    double *model, *arrays;                     /* the matrix and what the loop carries from step to step, as the step began */
    double *x0, *before, *references, *bases, *key, *ends, *point;
    Kept **buckets;
    int64_t slots, count;
    int64_t most;       /* how many matrices are kept for sets of commands; see ``Switching._most_kept`` */
    Kept *oldest, *newest;          /* of the kept matrices, by when each was last kept or recalled */
    double probe_time[3], probe_step[3];
    uint64_t probe_mode[3], probe_mode_was[3];  /* the commands of the event Sequences then */
    double *probe_data[3];
    /* What a step did to the kept matrices, to undo where the step is put back. */
    Kept **made;
    double **was;
    int64_t changes, noted;
    int stepping;
    double probe_time_was[3], probe_step_was[3];
    double *probe_data_was[3];
    /* What a step goes on with once Python has run the laws of the controllers that were due. */
    double t_new, dt, counts[3], unfinished, tolerance;
    int events_in_interval;
    /* For ``onward``: how often it failed for each set of controllers that sample together, and samples since;
       how the rates follow from how far they are off, and whether that is known; and room. */
    int32_t *refused;
    double *inverse, *look, *rest;
    int learned;
    /* The same where how fast the rates change is worked out too: with how the quantities read the rates, and
       how fast each unknown's own rate and each rate changed after the last sample. ``depth`` 1 says it is so. */
    double *deep_inverse, *reads, *bends, *both, *noise, *deep, *bend, *turn;
    double *rough;                              /* what rounding leaves of each quantity, where ``learn`` found it */
    int depth, deep_learned;
    /* The same for a model in which unknowns are solved for; see ``onward.c``. */
    struct Whole *whole;
    int32_t *asked;                             /* how often it failed for the controllers of this sample, or none */
    double *goes, goes_at;                      /* see ``goes_on`` */
    int apart, skipped;                         /* what ``carried.kept_values`` remembers: not ``together``, ``skipped`` */
    int known_rough;                            /* whether ``rough`` was found in this run */
    /* For a sample that moves nothing, see ``straight_on``: the rates that the last step left, when, the length of
       that step, and whether a step left them (1) or they were worked out at that time (2); the same as the step
       at hand began; the rates that this step left; whether a command that is held from step to step changed as
       it was accepted; how often in a row the rates were not kept, and samples since; and the largest that each
       rate has been at the end of a step that was taken here. */
    double *left, left_at, left_dt, *began, began_dt, *stepped, *looked, *peak;
    int left_kind, began_kind, held_moved, missed[2];
    /* What the first full steps with the matrix in use took, what later ones took above that, what the
       last steps took, and how much is waited for before a new matrix is made; see ``worn``. */
    double fresh, fresh_sum, debt, recent, old, patience;
    int fresh_count, judging;
    double next_start;                          /* when the next command starts after the step */
} Director;

static void whole_free(Director *d);
static int asked_kept(Director *d, double **b, const int64_t *D, double *F);

/* The largest of ``sizes`` among the rates of the vector that rate ``i`` is part of. */
static double vector_most(const int64_t *D, const double *sizes, int64_t i)
{
    const int64_t *first = D + D[T_CHAIN_WHOLE];
    double most = 0.0;
    int64_t j;
    for (j = first[i]; j < D[D_CHAINS]; j++) if (first[j] == first[i]) most = fmax(most, sizes[j]);
    return most;
}

static double *room(int64_t count) { return (double *)calloc((size_t)(count > 0 ? count : 1), sizeof(double)); }

/* How many kept matrices there are now, in every model: a run that keeps on replacing one must not add to it. */
static int64_t matrices;

FF_API int64_t ready_matrices(void) { return matrices; }

static double *hold(double *data)
{
    if (data) (((Block *)data) - 1)->held += 1;
    return data;
}

static void let_go(double *data)
{
    if (data) {
        Block *block = ((Block *)data) - 1;
        block->held -= 1;
        if (block->held <= 0) { free(block); matrices -= 1; }
    }
}

FF_API void *ready_director(int64_t values, int64_t previous, int64_t second, int64_t span, int64_t n,
                            int64_t controls, int64_t keys, int64_t bases, int64_t most)
{
    Director *d = (Director *)calloc(1, sizeof(Director));
    int i;
    d->values = values; d->previous = previous; d->second = second; d->span = span; d->n = n;
    d->controls = controls; d->keys = keys; d->history = 16 + 5 * n + controls;
    for (i = 0; i < 3; i++) {
        int64_t size = i == 0 ? values : i == 1 ? previous : second;
        d->start[i] = room(size); d->saved[i] = room(size); d->probed[i] = room(size); d->run[i] = room(size);
    }
    d->model = room(span); d->arrays = room(d->history);
    d->x0 = room(n); d->before = room(controls); d->references = room(n); d->bases = room(3 * bases);
    d->key = room(keys + 1);
    d->ends = room(2 * n); d->point = room(n);
    d->refused = (int32_t *)calloc((size_t)2 << (keys < 16 ? keys : 16), sizeof(int32_t));
    d->inverse = room(RATES * RATES); d->look = room(3 * n + 3 * bases); d->rest = room(n);
    d->deep_inverse = room(RATES * RATES); d->reads = room(RATES * RATES);
    d->bends = room(RATES * RATES); d->both = room(RATES * RATES); d->deep = room(7 * n + 5 * bases); d->noise = room(RATES * RATES);
    d->bend = room(n); d->turn = room(RATES); d->goes = room(2 * n); d->rough = room(bases);
    d->left = room(RATES); d->began = room(RATES); d->stepped = room(RATES); d->looked = room(4 * n);
    d->peak = room(RATES);
    d->left_at = NAN;
    d->slots = 1024;
    d->buckets = (Kept **)calloc((size_t)d->slots, sizeof(Kept *));
    d->most = most > 1 ? most : 1;
    return d;
}

/* Forget every kept matrix: a run starts with none. */
FF_API void ready_director_begin(void *given)
{
    Director *d = (Director *)given;
    int64_t i;
    for (i = 0; i < d->changes; i++) let_go(d->was[i]);
    d->learned = 0; d->deep_learned = 0; d->depth = 0; d->goes_at = NAN;
    d->known_rough = 0;
    d->left_at = NAN; d->left_kind = 0; d->missed[0] = d->missed[1] = 0;
    d->fresh_count = 0; d->fresh_sum = d->fresh = d->debt = d->recent = d->old = 0.0; d->patience = 1.0; d->judging = 0;
    memset(d->peak, 0, RATES * sizeof(double));
    if (d->whole) d->whole->there = d->whole->depth = 0;
    d->apart = d->skipped = 0;
    d->changes = 0;
    d->stepping = 0;
    for (i = 0; i < d->slots; i++) {
        Kept *kept = d->buckets[i];
        while (kept) { Kept *next = kept->next; let_go(kept->data); free(kept->key); free(kept); kept = next; }
        d->buckets[i] = 0;
    }
    d->count = 0;
    memset(d->refused, 0, ((size_t)2 << (d->keys < 16 ? d->keys : 16)) * sizeof(int32_t));
    d->oldest = d->newest = 0;
    for (i = 0; i < 3; i++) {
        let_go(d->probe_data[i]);
        d->probe_data[i] = 0; d->probe_time[i] = d->probe_step[i] = NAN;
    }
}

FF_API void ready_director_free(void *given)
{
    Director *d = (Director *)given;
    int i;
    ready_director_begin(d);
    whole_free(d);
    for (i = 0; i < 3; i++) { free(d->start[i]); free(d->saved[i]); free(d->probed[i]); free(d->run[i]); }
    free(d->model); free(d->arrays); free(d->x0); free(d->before); free(d->references); free(d->bases);
    free(d->key); free(d->ends); free(d->point); free(d->inverse); free(d->look); free(d->rest); free(d->deep_inverse); free(d->reads);
    free(d->bends); free(d->both); free(d->noise);
    free(d->deep); free(d->bend); free(d->turn); free(d->goes); free(d->rough); free(d->left); free(d->began); free(d->stepped); free(d->looked); free(d->peak); free(d->refused);
    free(d->buckets); free(d->made); free(d->was); free(d);
}

/* The commands in force and which matrix is meant, as the key of a kept matrix. */
#define SETTLE_KIND 3.0
#define LAST_SETTLE_KIND 4.0

static uint64_t key_of(Director *d, double **b, const int64_t *D, double kind)
{
    const double *R = b[VALUES];
    const int64_t *commands = D + D[T_EVENT_COMMANDS], *held = D + D[T_SAMPLE_HELD];
    uint64_t hash = 1469598103934665603ULL;
    int64_t i, count = 0;
    d->key[count++] = kind;
    for (i = 0; i < D[D_EVENTS]; i++) d->key[count++] = R[commands[2 * i] >= 0 ? commands[2 * i] : commands[2 * i + 1]];
    for (i = 0; i < D[D_SAMPLED]; i++)
        d->key[count++] = kind == LAST_SETTLE_KIND ? NAN : R[held[2 * i] >= 0 ? held[2 * i] : held[2 * i + 1]];
    for (i = 0; i < count; i++) {
        /* Zero is zero whatever its sign, and no command is no command. */
        double value = d->key[i];
        uint64_t bits;
        if (value == 0.0) value = 0.0;
        if (value != value) value = NAN;
        d->key[i] = value;
        memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
    }
    return hash;
}

static Kept *find(Director *d, uint64_t hash)
{
    Kept *kept = d->buckets[hash % (uint64_t)d->slots];
    for (; kept; kept = kept->next)
        if (kept->hash == hash && !memcmp(kept->key, d->key, (size_t)(d->keys + 1) * sizeof(double))) return kept;
    return 0;
}

/* ``kept`` was kept or recalled now: it is the newest. */
static void used(Director *d, Kept *kept)
{
    if (d->newest == kept) return;
    if (kept->older) kept->older->newer = kept->newer;
    else if (d->oldest == kept) d->oldest = kept->newer;
    if (kept->newer) kept->newer->older = kept->older;
    kept->older = d->newest;
    kept->newer = 0;
    if (d->newest) d->newest->newer = kept;
    else d->oldest = kept;
    d->newest = kept;
}

/* Forget the matrices that were kept or recalled longest ago, down to the most that are kept. Not inside a
   step, whose notes name the sets of commands it kept a matrix for. */
static void forget_old(Director *d)
{
    while (d->count > d->most && d->oldest) {
        Kept *kept = d->oldest, **place = &d->buckets[kept->hash % (uint64_t)d->slots];
        while (*place && *place != kept) place = &(*place)->next;
        if (*place) *place = kept->next;
        d->oldest = kept->newer;
        if (d->oldest) d->oldest->older = 0;
        else d->newest = 0;
        let_go(kept->data); free(kept->key); free(kept);
        d->count -= 1;
    }
}

/* Keep ``data`` as the matrix of the commands in force. Inside a step, what it took the place of is
   remembered until the step is over; outside one, it goes. */
static void keep(Director *d, double **b, const int64_t *D, double kind, double *data)
{
    uint64_t hash = key_of(d, b, D, kind);
    Kept *kept = find(d, hash);
    if (!kept) {
        kept = (Kept *)calloc(1, sizeof(Kept));
        kept->hash = hash;
        kept->key = room(d->keys + 1);
        memcpy(kept->key, d->key, (size_t)(d->keys + 1) * sizeof(double));
        kept->next = d->buckets[hash % (uint64_t)d->slots];
        d->buckets[hash % (uint64_t)d->slots] = kept;
        d->count += 1;
    }
    if (d->stepping) {
        if (d->changes == d->noted) {
            d->noted = d->noted ? 2 * d->noted : 64;
            d->made = (Kept **)realloc(d->made, (size_t)d->noted * sizeof(Kept *));
            d->was = (double **)realloc(d->was, (size_t)d->noted * sizeof(double *));
        }
        /* The note holds it in the place of the set of commands. */
        d->made[d->changes] = kept;
        d->was[d->changes] = kept->data;
        d->changes += 1;
    } else {
        let_go(kept->data);
    }
    kept->data = hold(data);
    used(d, kept);
    if (!d->stepping) forget_old(d);
}

/* A copy of ``count`` numbers from ``from`` on, which nothing holds yet. */
static double *copy_block(const double *from, int64_t count)
{
    Block *block = (Block *)malloc(sizeof(Block) + (size_t)(count > 0 ? count : 1) * sizeof(double));
    double *data = (double *)(block + 1);
    block->held = 0;
    matrices += 1;
    memcpy(data, from, (size_t)count * sizeof(double));
    return data;
}

/* The same of the matrix in use. */
static double *copy_model(Director *d, double **b, const int64_t *D)
{
    return copy_block(b[WORK] + D[W_MODEL], d->span);
}

FF_API int ready_recall_model(void *given, double **b, const int64_t *D, double kind);

/* The commands of the event Sequences in force, as one number. */
static uint64_t mode_of(double **b, const int64_t *D)
{
    const int64_t *commands = D + D[T_EVENT_COMMANDS];
    uint64_t hash = 1469598103934665603ULL, bits;
    int64_t i;
    for (i = 0; i < D[D_EVENTS]; i++) {
        double value = b[VALUES][commands[2 * i] >= 0 ? commands[2 * i] : commands[2 * i + 1]] + 0.0;
        memcpy(&bits, &value, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
    }
    return hash;
}

/* The matrix that look-ahead step ``k`` starts from: its own at this time, that of the commands in force, or
   else its last one, which a sampled command that never returns to an old value would never find again. */
static void recall_probe(Director *d, double **b, const int64_t *D, int k, double t0, double h0)
{
    int same = d->probe_data[k] && d->probe_step[k] == h0;
    if (!(same && d->probe_time[k] == t0)) {
        if (ready_recall_model(d, b, D, (double)k)) return;
        if (!same || !D[D_SAMPLED] || d->probe_mode[k] != mode_of(b, D)) return;
    }
    memcpy(b[WORK] + D[W_MODEL], d->probe_data[k], (size_t)d->span * sizeof(double));
}

/* Keep ``data`` as the matrix of look-ahead step ``k`` at this time. */
static void keep_probe(Director *d, double **b, const int64_t *D, int k, double t0, double h0, double *data)
{
    let_go(d->probe_data[k]);
    d->probe_mode[k] = mode_of(b, D);
    d->probe_time[k] = t0; d->probe_step[k] = h0; d->probe_data[k] = hold(data);
}

/* ``Switching._keep_model``. */
FF_API void ready_keep_model(void *given, double **b, const int64_t *D, double kind)
{
    Director *d = (Director *)given;
    keep(d, b, D, kind, copy_model(d, b, D));
}

/* ``Switching._recall_model``: 1 where a matrix was kept for the commands in force. */
FF_API int ready_recall_model(void *given, double **b, const int64_t *D, double kind)
{
    Director *d = (Director *)given;
    Kept *kept = find(d, key_of(d, b, D, kind));
    if (!kept || !kept->data) return 0;
    used(d, kept);
    memcpy(b[WORK] + D[W_MODEL], kept->data, (size_t)d->span * sizeof(double));
    return 1;
}

/* A matrix that has grown old is made anew. The loop makes a new one only where the step at hand would take more
   iterations than a matrix costs, so that an old one which leaves every step a few iterations more stays in use
   for good: a vehicle in turbulence took six iterations for a step where a new matrix takes four. So what the
   first full steps with a matrix take is held to be what a new one gives, the iterations that later steps take
   above that are added up, and once they have cost what a new matrix costs, the next step starts with one.
   Where the new one did not help, as in a model whose steps take as many with any matrix, twice as much is
   waited for the next time, and so on. The matrix that is taken again for the commands in force at a sample or
   a switch goes on with what was added up: it is most often the one that was in use. */
#define FRESH_STEPS 4
#define FRESH_SLACK 0.25
#define FRESH_HELPS 0.5
#define PATIENCE_MOST 64.0

static void worn(Director *d, double **b, const int64_t *D)
{
    double *state = b[WORK] + D[W_MODEL];
    if (D[D_MATRIX_COST] > 0 && d->fresh_count == FRESH_STEPS && state[0] != 0.0
            && d->debt >= d->patience * (double)D[D_MATRIX_COST]) {
        state[0] = 0.0;
        d->old = d->recent; d->judging = 1;
        d->fresh_count = 0; d->fresh_sum = 0.0; d->debt = 0.0;
    }
}

/* Note what a full step took with the matrix in use; see ``worn``. */
static void wear(Director *d, const double *F)
{
    double took = F[F_ITERATIONS];
    if (F[F_BUILDS] > 0.0) {
        /* A new matrix, which this step may have made after some iterations with the old one. */
        d->fresh_count = 0; d->fresh_sum = 0.0; d->debt = 0.0;
        return;
    }
    if (d->fresh_count < FRESH_STEPS) {
        d->fresh_sum += took;
        if (++d->fresh_count == FRESH_STEPS) {
            d->fresh = d->fresh_sum / FRESH_STEPS;
            if (d->judging) {
                d->patience = d->fresh > d->old - FRESH_HELPS ? fmin(2.0 * d->patience, PATIENCE_MOST) : 1.0;
                d->judging = 0;
            }
        }
    } else {
        d->debt += took - d->fresh - FRESH_SLACK;
        if (d->debt < 0.0) d->debt = 0.0;
    }
    d->recent += (took - d->recent) / FRESH_STEPS;
}

/* The matrix of the consistency solve, kept for the commands in force beside those of the steps. Where
   ``uses_last_settle`` says so, the last one is kept for whatever the samples command, too. */
FF_API void ready_keep_settle(void *given, double **b, const int64_t *D)
{
    Director *d = (Director *)given;
    double *data = copy_block(b[WORK] + D[W_SETTLE_KEPT], D[W_SETTLE_KEPT_STOP] - D[W_SETTLE_KEPT]);
    keep(d, b, D, SETTLE_KIND, data);
    if (D[D_LAST_SETTLE]) keep(d, b, D, LAST_SETTLE_KIND, data);
}

FF_API int ready_recall_settle(void *given, double **b, const int64_t *D)
{
    Director *d = (Director *)given;
    Kept *kept = find(d, key_of(d, b, D, SETTLE_KIND));
    if (D[D_LAST_SETTLE] && (!kept || !kept->data)) kept = find(d, key_of(d, b, D, LAST_SETTLE_KIND));
    if (!kept || !kept->data) return 0;
    used(d, kept);
    memcpy(b[WORK] + D[W_SETTLE_KEPT], kept->data, (size_t)(D[W_SETTLE_KEPT_STOP] - D[W_SETTLE_KEPT]) * sizeof(double));
    return 1;
}

static void save(double **b, Director *d, double **into)
{
    memcpy(into[0], b[VALUES], (size_t)d->values * sizeof(double));
    memcpy(into[1], b[PREVIOUS], (size_t)d->previous * sizeof(double));
    memcpy(into[2], b[SECOND], (size_t)d->second * sizeof(double));
}

static void restore(double **b, Director *d, double **from)
{
    memcpy(b[VALUES], from[0], (size_t)d->values * sizeof(double));
    memcpy(b[PREVIOUS], from[1], (size_t)d->previous * sizeof(double));
    memcpy(b[SECOND], from[2], (size_t)d->second * sizeof(double));
}

/* The arrays the loop carries from step to step: inputs, flags, prior, last, oldest, controls, start, x. */
static void history(double **b, Director *d, const int64_t *D, double *kept, int back)
{
    static const int names[8] = { W_INPUTS, W_FLAGS, W_PRIOR, W_LAST, W_OLDEST, W_CONTROLS, W_START, W_X };
    int64_t sizes[8], i, at = 0;
    sizes[0] = sizes[1] = 8; sizes[2] = sizes[3] = sizes[4] = sizes[6] = sizes[7] = d->n; sizes[5] = d->controls;
    for (i = 0; i < 8; i++) {
        double *where = b[WORK] + D[names[i]];
        if (back) memcpy(where, kept + at, (size_t)sizes[i] * sizeof(double));
        else memcpy(kept + at, where, (size_t)sizes[i] * sizeof(double));
        at += sizes[i];
    }
}

static int entry(double **b, int64_t which)
{
    Model *m = (Model *)b[MODEL];
    if (which < 0) return OK;
    m->calls[which] += 1;
    return list(b, which);
}

static double resolution(double a, double c)
{
    double scale = 1.0;
    if (fabs(a) > scale) scale = fabs(a);
    if (fabs(c) > scale) scale = fabs(c);
    return RESOLUTION * scale;
}

/* ``Switching._context``. */
static void context(double **b, const int64_t *D, double dt, int stored)
{
    double *R = b[VALUES];
    const int64_t *modes = D + D[T_MODES], *steps = D + D[T_STEPS];
    int64_t i;
    b[SCALARS][0] = dt;
    /* What components read as the step size. */
    for (i = 0; i < D[D_STEPS]; i++) R[steps[i]] = dt;
    for (i = 0; i < D[D_MODES]; i++) R[modes[i]] = stored ? 1.0 : 0.0;
    if (D[D_H] >= 0 && dt > 0.0) R[D[D_H]] = dt;
}

/* ``Switching._attempt`` for a backward Euler step with its rates over the step itself; 1 when it was solved. */
static int attempt_step(double **b, const int64_t *D, double *F, double t_new, double dt, double rtol, int ahead, double mode)
{
    double *R = b[VALUES], *trial = b[WORK] + D[W_TRIAL], *fine = b[WORK] + D[W_FINE];
    const int64_t *unknowns = D + D[T_UNKNOWNS];
    double nominal = F[F_STEP_NOMINAL];
    int short_step = nominal != 0.0 && dt < ORDINARY * nominal;
    int64_t j;
    /* A step shorter than a look-ahead step may take its rates over one: that is Python's to decide. */
    if (D[D_HISTORIES] && F[F_RATE_NOMINAL] > 0.0 && isfinite(F[F_RATE_NOMINAL])
            && dt > 0.0 && dt < F[F_PROBE_FRACTION] * F[F_RATE_NOMINAL]) return -1;
    context(b, D, dt, 0);
    memset(trial, 0, 13 * sizeof(double));
    trial[TR_NEW] = t_new; trial[TR_DT] = dt; trial[TR_RTOL] = rtol;
    trial[TR_SHORTER] = 1.0;
    if (short_step && D[D_HOLDS_STEP]) {
        double shorter = dt / nominal;
        trial[TR_SHORTER] = shorter > SHORTEST_DIFFERENCE ? shorter : SHORTEST_DIFFERENCE;
        trial[TR_FIRST] = rtol * dt / nominal;
    }
    if (short_step && (ahead || D[D_HOLDS_STEP])) {
        double scale = rtol * dt / nominal;
        for (j = 0; j < D[D_N]; j++) {
            double size = fabs(R[unknowns[j]]);
            fine[j] = scale * (size > 1.0 ? size : 1.0);
        }
        trial[TR_FINE] = 1.0;
    }
    trial[TR_MODE] = mode;
    if (loop_attempt(b) != 0) return -1;
    F[F_ATTEMPTS] += 1.0;
    F[F_RESIDUAL_CALLS] += trial[TR_CALLS];
    F[F_BUILDS_TOTAL] += trial[TR_BUILDS];
    F[F_CALLS] = trial[TR_CALLS]; F[F_BUILDS] = trial[TR_BUILDS]; F[F_ITERATIONS] = trial[TR_ITERATIONS];
    if (trial[TR_STATUS] != 0.0) return trial[TR_STATUS] == 1.0 ? -1 : 0;
    F[F_SOLVED] += 1.0;
    return 1;
}

/* ``SequenceSwitches._requests_from``: 1 where an event Sequence asks for another command with these inputs,
   -1 where its function cannot say. ``inputs`` gives where the inputs of each lie; ``limits`` whether a
   switch taken just before decides the time the function is asked at. */
static int asks(double **b, const int64_t *D, const double *F, double time, const double *inputs, int limits)
{
    double *R = b[VALUES];
    const int64_t *times = D + D[T_ASK_TIMES], *places = D + D[T_ASK_INPUTS], *changes = D + D[T_ASK_CHANGES];
    const int64_t *sizes = D + D[T_EVENT_SIZES];
    int64_t i, k, at = 0;
    for (i = 0; i < D[D_EVENTS]; i++) {
        double asked = time;
        if (limits && F[F_RIGHT_LIMITS + 2 * i] == F[F_RIGHT_LIMITS + 2 * i]
                && fabs(time - F[F_RIGHT_LIMITS + 2 * i]) <= resolution(time, F[F_RIGHT_LIMITS + 2 * i])
                && F[F_RIGHT_LIMITS + 2 * i + 1] > time)
            asked = F[F_RIGHT_LIMITS + 2 * i + 1];
        R[times[i]] = asked;
        for (k = 0; k < sizes[i]; k++) R[places[i] + k] = inputs[at + k];
        at += sizes[i];
    }
    if (entry(b, D[D_ASKS]) != 0) return -1;
    for (i = 0; i < D[D_EVENTS]; i++) if (R[changes[i]] != 0.0) return 1;
    return 0;
}

/* ``Switching._guards``: the guard inputs of every event Sequence at the buffers' point, one after the other. */
static int guards(double **b, const int64_t *D, double *into)
{
    const double *R = b[VALUES];
    const int64_t *places = D + D[T_EVENT_INPUTS], *sizes = D + D[T_EVENT_SIZES];
    int64_t i, k, at = 0;
    if (entry(b, D[D_INPUTS]) != 0) return -1;
    for (i = 0; i < D[D_EVENTS]; i++)
        for (k = 0; k < sizes[i]; k++) into[at++] = R[places[i] + k];
    return 0;
}

/* ``Switching._settle_rows`` where every unknown that is solved for moves. */
static int settle_rows(Director *d, double **b, const int64_t *D, double *F, double rtol)
{
    double *R = b[VALUES], *work = b[WORK], *base = work + D[W_BASE], *numbers = work + D[W_SETTLE];
    const int64_t *unknowns = D + D[T_UNKNOWNS];
    double worst = 0.0;
    int64_t i;
    for (i = 0; i < D[D_N]; i++) base[i] = R[unknowns[i]];
    for (i = 0; i < D[D_PAIRS]; i++) base[D[D_N] + i] = NAN;
    for (i = 0; i <= S_WHY; i++) numbers[i] = 0.0;
    numbers[S_RTOL] = rtol;
    if (!ready_recall_settle(d, b, D)) for (i = 0; i < 4; i++) (work + D[W_SETTLE_KEPT])[i] = 0.0;
    if (loop_settle(b) != 0) return 0;
    if (numbers[S_STATUS] == 0.0 && numbers[S_ITERATED] != 0.0) ready_keep_settle(d, b, D);
    F[F_SETTLE_CALLS] += numbers[S_CALLS];
    if (numbers[S_STATUS] != 0.0 || !isfinite(numbers[S_ERROR]) || numbers[S_ERROR] > rtol) return 0;
    for (i = 0; i < D[D_SETTLE_M]; i++) worst = fmax(worst, fabs((work + D[W_SETTLE_RESIDUAL])[i]));
    F[F_SETTLE_ERROR] = numbers[S_ERROR]; F[F_SETTLE_WORST] = worst;
    return 1;
}

/* ``Switching._settle``: the components at the point, with the rates it stored, and the unknowns that are
   solved for where there are some. */
static int settle(Director *d, double **b, const int64_t *D, double *F, double t, const double *references, double rtol, int ask)
{
    double *R = b[VALUES], *flags = b[WORK] + D[W_FLAGS];
    const int64_t *unknowns = D + D[T_UNKNOWNS], *fixed = D + D[T_FIXED];
    const int64_t *set = D + D[T_SET], *into = D + D[T_RESTART_INTO], *from = D + D[T_RESTART_FROM];
    int64_t i;
    for (i = 0; i < D[D_FIXED]; i++) if (!isfinite(references[i])) return 0;
    context(b, D, 0.0, 1);
    R[D[D_CLOCK]] = t;
    if (D[D_REFERENCES] >= 0) for (i = 0; i < D[D_FIXED]; i++) R[D[D_REFERENCES] + i] = references[i];
    for (i = 0; i < D[D_FIXED]; i++) if (set[i]) R[fixed[i]] = references[i];
    if (entry(b, D[D_COMMANDS]) != 0) return 0;
    if (D[D_SETTLER]) {
        if (ask && asked_kept(d, b, D, F)) return 0;
        if (!settle_rows(d, b, D, F, rtol)) return 0;
    } else {
        for (i = 0; i < D[D_N]; i++) b[X][i] = R[unknowns[i]];
        if (entry(b, D[D_PLAIN]) != 0) return 0;
        F[F_SETTLE_CALLS] += 1.0;
    }
    F[F_SETTLES] += 1.0;
    for (i = 0; i < D[D_FIXED]; i++) {
        double off = set[i] ? 0.0 : rtol * fmax(fabs(references[i]), 1.0);
        if (!isfinite(R[fixed[i]]) || fabs(R[fixed[i]] - references[i]) > off) return 0;
    }
    if (entry(b, D[D_FORMULA]) != 0) return 0;
    for (i = 0; i < D[D_RESTARTS]; i++) b[PREVIOUS][into[i]] = R[from[i]];
    if (entry(b, D[D_RESTART]) != 0) return 0;
    for (i = 0; i < 7; i++) flags[i] = 0.0;
    F[F_SETTLED] = 1.0;
    return 1;
}

static int bases(double **b, const int64_t *D, double *into)
{
    const double *R = b[VALUES];
    const int64_t *slots = D + D[T_PROBE_SLOTS];
    int64_t i;
    if (entry(b, D[D_PROBE]) != 0) return 0;
    for (i = 0; i < D[D_BASES]; i++) into[i] = R[slots[i]];
    return 1;
}

/* ``Switching._probe``: the rate of each quantity from two steps ahead that are not kept, into ``rates``. */
static int probe(Director *d, double **b, const int64_t *D, double *F, double t0, double rtol, double *rates)
{
    double h0 = F[F_RATE_NOMINAL] * F[F_PROBE_FRACTION], *flags = b[WORK] + D[W_FLAGS];
    const int64_t *chain = D + D[T_CHAIN_BASE];
    int64_t count = D[D_BASES], i;
    int k;
    if (!D[D_CHAINS]) return 1;
    if (!(F[F_RATE_NOMINAL] > 0.0) || !isfinite(F[F_RATE_NOMINAL])) return 0;
    /* A step ahead that a command starts in is no way to find a rate. */
    if (isfinite(d->next_start) && d->next_start <= t0 + 2.0 * h0 + resolution(d->next_start, t0 + 2.0 * h0)) return 0;
    save(b, d, d->probed);
    if (!bases(b, D, d->bases)) return 0;
    for (k = 1; k <= 2; k++) {
        double dt = k * h0;
        double *data;
        recall_probe(d, b, D, k, t0, h0);
        if (attempt_step(b, D, F, t0 + dt, dt, rtol, 1, 1.0) != 1) return 0;
        data = copy_model(d, b, D);
        keep_probe(d, b, D, k, t0, h0, data);
        keep(d, b, D, (double)k, data);
        if (!bases(b, D, d->bases + k * count)) return 0;
        restore(b, d, d->probed);
        for (i = 0; i < 7; i++) flags[i] = 0.0;
    }
    for (i = 0; i < D[D_CHAINS]; i++) {
        int64_t base = chain[i];
        double rate = F[F_W0] * d->bases[base];
        rate = rate + F[F_W1] * d->bases[count + base];
        rate = rate + F[F_W2] * d->bases[2 * count + base];
        rates[i] = rate;
    }
    return 1;
}

/* ``Switching._reads_new_rates``: -1 where the quantities cannot be evaluated. */
static int reads_new_rates(Director *d, double **b, const int64_t *D, const double *F, const double *rates)
{
    const int64_t *chain = D + D[T_CHAIN_BASE];
    int64_t count = D[D_BASES], i;
    double *now = d->bases + count;
    if (!bases(b, D, now)) return -1;
    for (i = 0; i < D[D_CHAINS]; i++) {
        double shift = fabs(F[F_W0] * (now[chain[i]] - d->bases[chain[i]])), size = fabs(rates[i]);
        if (!(shift <= RATE_TOLERANCE * (size > 1.0 ? size : 1.0))) return 1;
    }
    return 0;
}

/* The model at the unknowns ``x`` and ``time``, for ``onward``: its rows with the rates in them, and the
   quantities whose rates are read. 0 where it cannot be evaluated. */
static int look(double **b, const int64_t *D, double *F, const double *x, double time, double *rows, double *quantities)
{
    b[VALUES][D[D_CLOCK]] = time;
    if (entry(b, D[D_COMMANDS]) != 0) return 0;
    F[F_RESIDUAL_CALLS] += 1.0;
    memcpy(b[X], x, (size_t)D[D_N] * sizeof(double));
    if (entry(b, D[D_PLAIN]) != 0) return 0;
    memcpy(rows, b[OUT], (size_t)D[D_N] * sizeof(double));
    return bases(b, D, quantities);
}

static int sample_due(const double *F, int64_t i, double time);
static double uneven(int64_t i, double rate, double quantity, double step);

/* ``Onward._rough``: what rounding leaves of each quantity whose rate is read, at the unknowns ``x`` with ``rates``,
   into ``rough``. ``rows`` and ``here`` are the rows and the quantities at the point itself. The model is evaluated
   at points just after it, as the looks lie along the rates of the integrated States, and about as far as the
   farthest of them: so near that a quantity which changes smoothly shows next to nothing in its third differences,
   and far enough apart that one carried on a large number shows how that is rounded. The point is not among
   them: a value may jump just after it.
   0 where it cannot be evaluated; the buffers end with ``rates``. */
static int rough_at(double **b, const int64_t *D, double *F, double t, double step, const double *x,
                    const double *rates, const double *rows, const double *here, double *rough)
{
    const int64_t *known = D + D[T_CHAIN_KNOWN], *chain = D + D[T_CHAIN_BASE];
    int64_t n = D[D_N], m = D[D_CHAINS], count = D[D_BASES], fixed = D[D_FIXED], i;
    double *work = room(3 * n + (NEAR_POINTS + 1) * count), *point = work, *other = point + n, *way = other + n;
    double *near = way + n, fast = 0.0, reach;
    int k, made = 0;
    if (!work) return 0;
    for (i = 0; i < n; i++) {
        way[i] = i < fixed ? rows[i] : 0.0;
        if (!isfinite(way[i])) goto over;
        fast = fmax(fast, fabs(way[i]) / fmax(fabs(x[i]), 1.0));
    }
    reach = NEAR_BY * (fast > 0.0 ? fmin(step, 1.0 / fast) : step);
    for (k = 1; k <= NEAR_POINTS; k++) {
        for (i = 0; i < n; i++) point[i] = x[i] + k * reach * way[i];
        for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i] + k * reach * uneven(i, rates[i], here[chain[i]], step);
        if (!look(b, D, F, point, t + k * reach, other, near + k * count)) goto over;
    }
    for (i = 0; i < count; i++) {
        double worst = 0.0, coarse = INFINITY, most = 0.0;
        for (k = 4; k <= NEAR_POINTS; k++) {
            double third = fabs(near[k * count + i] - 3.0 * near[(k - 1) * count + i] + 3.0 * near[(k - 2) * count + i]
                                - near[(k - 3) * count + i]);
            if (!(third <= worst)) worst = third;
        }
        rough[i] = worst / sqrt(20.0);
        if (!isfinite(rough[i])) goto over;
        /* A bend or a jump of the quantity between the points is no rounding. What is carried on a large number
           moves in whole steps of what that is rounded to, and by few of them: no more than half such a step
           counts, and nothing where the quantity moves by steps as fine as its own size has; ``onward._steps``. */
        for (k = 2; k <= NEAR_POINTS; k++) {
            double move = fabs(near[k * count + i] - near[(k - 1) * count + i]);
            if (move > 0.0) {
                int exponent;
                int64_t whole = (int64_t)(frexp(move, &exponent) * 9007199254740992.0);
                double lowest = ldexp((double)(whole & -whole), exponent - 53);
                if (lowest < coarse) coarse = lowest;
                if (move > most) most = move;
            }
        }
        if (!isfinite(coarse) || most > COARSE * coarse) coarse = 0.0;
        if (0.5 * coarse < rough[i]) rough[i] = 0.5 * coarse;
    }
    made = 1;
over:
    for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i];
    free(work);
    return made;
}

/* ``onward._slope`` */
static double slope(double here, double near, double far, double reach)
{
    return (4.0 * (near - here) - (far - here)) / (2.0 * reach);
}

/* ``onward._uneven`` for rate ``i`` */
static double uneven(int64_t i, double rate, double quantity, double step)
{
    double whole, share = 0.5 + 0.5 * modf(0.6180339887498949 * (double)(i + 1), &whole);
    return share * fmax(fabs(rate), 1.0e-4 * fabs(quantity) / step) / step;
}

/* ``Onward.rates`` where every unknown is an integrated State itself: how fast each changes is then its
   row, and only the rates are searched for, into ``rates``. ``d->inverse`` is how the rates follow from
   how far they are off. It begins as if no rate followed from another, and learns that on the way
   (Broyden's method); the next sample goes on with it. 0 where the rates are not found. */
static int straight(Director *d, double **b, const int64_t *D, double *F, double t, double step, double close,
                    double *rates)
{
    const int64_t *unknowns = D + D[T_UNKNOWNS], *known = D + D[T_CHAIN_KNOWN], *chain = D + D[T_CHAIN_BASE];
    const double *lower = b[WORK] + D[W_LOWER], *upper = b[WORK] + D[W_UPPER];
    int64_t n = D[D_N], m = D[D_CHAINS], count = D[D_BASES], i, j;
    double *x = d->look, *point = x + n, *rows = point + n, *here = rows + n, *near = here + count, *far = near + count;
    double by[RATES], off[RATES], last[RATES], moved[RATES], largest[RATES], begun[RATES], *inverse = d->inverse;
    double ahead = AHEAD;
    int number, side, found = 0;

    if (!d->learned) {
        for (i = 0; i < m * m; i++) inverse[i] = 0.0;
        for (i = 0; i < m; i++) inverse[i * m + i] = 1.0;
        d->learned = 1;
    }
    save(b, d, d->probed);
    for (i = 0; i < n; i++) if (!isfinite(x[i] = b[VALUES][unknowns[i]])) return 0;
    for (i = 0; i < m; i++) {
        if (!isfinite(rates[i] = b[VALUES][known[i]])) return 0;
        largest[i] = fabs(begun[i] = rates[i]);
    }
    context(b, D, -1.0, 1);
    for (number = 0; number < ROUNDS && !found; number++) {
        double fast = 0.0, whole, reach, along = 0.0, square = 0.0;
        int rounded = 0;
        for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i];
        if (!look(b, D, F, x, t, rows, here)) break;
        if (!d->known_rough) {
            /* How the quantities are rounded is found once in a run, and again where ``learn`` looks. */
            d->known_rough = rough_at(b, D, F, t, step, x, rates, rows, here, d->rough);
            if (!d->known_rough) break;
        }
        for (i = 0; i < n; i++) {
            double share = fabs(rows[i]) / fmax(fabs(x[i]), 1.0);
            if (!isfinite(share)) break;
            if (share > fast) fast = share;
        }
        if (i < n) break;
        whole = fast * step > 1.0 ? 1.0 / fast : step;
        reach = ahead * whole;
        for (side = 1; side <= 2; side++) {
            for (i = 0; i < n; i++) {
                point[i] = x[i] + side * reach * rows[i];
                if (point[i] < lower[i] || point[i] > upper[i]) break;
            }
            if (i < n) break;
            for (i = 0; i < m; i++) {
                double share = uneven(i, rates[i], here[chain[i]], step);
                b[VALUES][known[i]] = rates[i] + side * reach * (number % 2 ? -share : share);
            }
            if (!look(b, D, F, point, t + side * reach, d->rest, side == 1 ? near : far)) break;
        }
        if (side <= 2) break;
        for (i = 0; i < m; i++) by[i] = 0.0;
        for (j = 0; j < m; j++) {
            int64_t base = chain[j];
            off[j] = slope(here[base], near[base], far[base], reach) - rates[j];
            for (i = 0; i < m; i++) by[i] += inverse[i * m + j] * off[j];
        }
        if (number) {
            for (i = 0; i < m; i++) {
                double weight = 1.0 / fmax(largest[i], 1.0e-300);
                along += last[i] * weight * by[i] * weight;
                square += last[i] * weight * last[i] * weight;
            }
            if (isfinite(along) && square - along > 0.1 * square) {
                for (j = 0; j < m; j++) {
                    moved[j] = 0.0;
                    for (i = 0; i < m; i++) {
                        double weight = 1.0 / fmax(largest[i], 1.0e-300);
                        moved[j] += last[i] * weight * weight * inverse[i * m + j];
                    }
                }
                for (i = 0; i < m; i++)
                    for (j = 0; j < m; j++) inverse[i * m + j] += by[i] * moved[j] / (square - along);
                for (i = 0; i < m; i++) by[i] *= 1.0 + along / (square - along);
            }
        }
        found = 1;
        for (i = 0; i < m; i++) {
            double size, source = fabs(here[chain[i]]);
            if (!isfinite(by[i])) { number = ROUNDS; found = 0; break; }
            rates[i] += by[i];
            last[i] = by[i];
            if (fabs(rates[i]) > largest[i]) largest[i] = fabs(rates[i]);
            size = close * fmax(fabs(rates[i]), BEFORE * largest[i]);
            if (ROUGHER * d->rough[chain[i]] > 16.0 * ROUNDED * source) {
                /* A quantity that is rounded by more than its size says gives its rate only to a look far enough. */
                source = ROUGHER * d->rough[chain[i]];
                if (ahead < FARTHEST && source / 16.0 / reach > size) found = 0;
            } else source = 16.0 * ROUNDED * source;
            /* And one that the last step moved shows nothing at all across looks that are too near. */
            if (ahead < FARTHEST && begun[i] != 0.0 && near[chain[i]] == here[chain[i]] && far[chain[i]] == here[chain[i]]) {
                found = 0;
                rounded = 1;
            }
            /* The equation too: ``inverse`` is learned on the way, and may have shrunk what is left of it. */
            if (!(fmax(fabs(by[i]), 0.25 * fabs(off[i])) <= size + source / (FARTHEST * whole))) found = 0;
            if (source / 16.0 / reach > size) rounded = 1;
        }
        ahead = rounded ? fmin(FARTHER * ahead, FARTHEST) : NEARER * ahead;
    }
    for (i = 0; found && i < m; i++) if (!isfinite(rates[i])) found = 0;
    if (!found) d->learned = 0;
    restore(b, d, d->probed);
    return found;
}

/* The inverse of the ``m`` by ``m`` matrix ``a``, which it overwrites, into ``inverse``. 0 where there is none. */
static int inverted(double *a, double *inverse, int64_t m)
{
    int64_t i, j, k, best;
    for (i = 0; i < m * m; i++) inverse[i] = 0.0;
    for (i = 0; i < m; i++) inverse[i * m + i] = 1.0;
    for (k = 0; k < m; k++) {
        double pivot;
        for (best = k, i = k + 1; i < m; i++) if (fabs(a[i * m + k]) > fabs(a[best * m + k])) best = i;
        pivot = a[best * m + k];
        if (!isfinite(pivot) || pivot == 0.0) return 0;
        for (j = 0; j < m; j++) {
            double held = a[k * m + j], other = inverse[k * m + j];
            a[k * m + j] = a[best * m + j] / pivot; a[best * m + j] = best == k ? a[k * m + j] : held;
            inverse[k * m + j] = inverse[best * m + j] / pivot; inverse[best * m + j] = best == k ? inverse[k * m + j] : other;
        }
        for (i = 0; i < m; i++) {
            double by = a[i * m + k];
            if (i == k || by == 0.0) continue;
            for (j = 0; j < m; j++) {
                a[i * m + j] -= by * a[k * m + j];
                inverse[i * m + j] -= by * inverse[k * m + j];
            }
        }
    }
    for (i = 0; i < m * m; i++) if (!isfinite(inverse[i])) return 0;
    return 1;
}

/* ``c`` = ``a`` times ``b``, each ``m`` by ``m`` */
static void times(const double *a, const double *b, double *c, int64_t m)
{
    int64_t i, j, k;
    for (i = 0; i < m * m; i++) c[i] = 0.0;
    for (i = 0; i < m; i++) for (k = 0; k < m; k++) if (a[i * m + k] != 0.0)
        for (j = 0; j < m; j++) c[i * m + j] += a[i * m + k] * b[k * m + j];
}

/* ``Onward._look`` for ``deeper``, from moving each rate by about its size: how the rates follow from how far
   they are off, the same with how fast they change, how the quantities read the rates, and how how fast they
   change moves with the rates. */
static int learn(Director *d, double **b, const int64_t *D, double *F, double t, double step, const double *rates)
{
    const int64_t *known = D + D[T_CHAIN_KNOWN], *chain = D + D[T_CHAIN_BASE];
    int64_t n = D[D_N], m = D[D_CHAINS], count = D[D_BASES], i, j;
    double *x = d->deep, *point = x + n, *rows = point + n, *other = rows + n, *change = other + n;
    double *here = d->deep + 6 * n;
    double *near = here + count, *moved = near + count, *far = moved + count, *a = d->deep_inverse;
    double reach, whole, fast = 0.0;

    for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i];
    if (!look(b, D, F, x, t, rows, here)) return 0;
    d->known_rough = rough_at(b, D, F, t, step, x, rates, rows, here, d->rough);
    if (!d->known_rough) return 0;
    for (i = 0; i < n; i++) fast = fmax(fast, fabs(rows[i]) / fmax(fabs(x[i]), 1.0));
    if (!isfinite(fast)) return 0;
    whole = fast * step > 1.0 ? 1.0 / fast : step;
    reach = AHEAD * whole;
    for (i = 0; i < n; i++) point[i] = x[i] + reach * rows[i];
    if (!look(b, D, F, point, t + reach, other, near)) return 0;
    for (j = 0; j < m; j++) {
        double by = fmax(fabs(rates[j]), 1.0e-4 * fabs(here[chain[j]]) / step);
        if (by == 0.0) by = 1.0;
        b[VALUES][known[j]] = rates[j] + by;
        if (!look(b, D, F, x, t, other, moved)) return 0;
        b[VALUES][known[j]] = rates[j];
        for (i = 0; i < n; i++) { change[i] = other[i] - rows[i]; point[i] = x[i] + reach * other[i]; }
        if (!look(b, D, F, point, t + reach, other, far)) return 0;
        for (i = 0; i < m; i++) {
            d->reads[i * m + j] = (moved[chain[i]] - here[chain[i]]) / by;
            a[i * m + j] = (i == j ? 1.0 : 0.0) - (far[chain[i]] - near[chain[i]]) / (reach * by);
        }
        for (i = 0; i < n; i++) point[i] = x[i] + reach * change[i];
        if (!look(b, D, F, point, t, other, far)) return 0;
        for (i = 0; i < n; i++) point[i] = x[i] + whole * (other[i] - rows[i]);
        if (!look(b, D, F, point, t, other, far)) return 0;
        for (i = 0; i < m; i++) d->bends[i * m + j] = (far[chain[i]] - here[chain[i]]) / (reach * whole * by);
    }
    {
        double *work = (double *)malloc((size_t)(3 * m * m) * sizeof(double));
        double *whole_of = work, *inverse = work + m * m, *held = inverse + m * m;
        int found = 0;
        if (work) {
            memcpy(held, a, (size_t)(m * m) * sizeof(double));
            found = inverted(a, inverse, m);
        }
        if (found) {
            memcpy(a, inverse, (size_t)(m * m) * sizeof(double));
            times(d->reads, a, inverse, m);
            times(inverse, d->bends, whole_of, m);
            for (i = 0; i < m * m; i++) held[i] -= whole_of[i];
            found = inverted(held, d->both, m);
        }
        if (found) {
            times(d->reads, a, inverse, m);
            times(d->both, inverse, d->noise, m);
            for (i = 0; i < m * m; i++) d->noise[i] = fabs(d->noise[i]);
        }
        free(work);
        if (!found) return 0;
    }
    for (i = 0; i < n; i++) d->bend[i] = 0.0;
    for (i = 0; i < m; i++) d->turn[i] = uneven(i, rates[i], here[chain[i]], step);
    return 1;
}

/* ``Onward._solved`` at depth 1, with the unknowns of ``straight``: how fast the rates change is worked out too. */
static int deeper(Director *d, double **b, const int64_t *D, double *F, double t, double step, double close,
                  double *rates)
{
    static const double first[4] = {-11.0 / 6.0, 3.0, -1.5, 1.0 / 3.0}, second[4] = {2.0, -5.0, 4.0, -1.0};
    const int64_t *unknowns = D + D[T_UNKNOWNS], *known = D + D[T_CHAIN_KNOWN], *chain = D + D[T_CHAIN_BASE];
    const double *lower = b[WORK] + D[W_LOWER], *upper = b[WORK] + D[W_UPPER];
    int64_t n = D[D_N], m = D[D_CHAINS], count = D[D_BASES], i, j;
    double *x = d->deep, *point = x + n, *rows = point + n, *sources = d->deep + 6 * n, *bended = sources + 4 * count;
    double off[RATES], bent[RATES], by[RATES], changes[RATES], largest[RATES], begun[RATES], *turn = d->turn, *bend = d->bend;
    int number, side, found = 0, fresh = !d->deep_learned;

    save(b, d, d->probed);
    for (i = 0; i < n; i++) if (!isfinite(x[i] = b[VALUES][unknowns[i]])) return 0;
    for (i = 0; i < m; i++) if (!isfinite(begun[i] = b[VALUES][known[i]])) return 0;
    context(b, D, -1.0, 1);
    while (1) {
        for (i = 0; i < m; i++) largest[i] = fabs(rates[i] = begun[i]);
        if (fresh && !learn(d, b, D, F, t, step, rates)) break;
        for (number = 0; number < DEEP_ROUNDS && !found; number++) {
            double fast = 0.0, whole, reach, nearly = number < FEW ? close : fmin(NEARLY * close, CLOSE);
            if (number == DEEP_ROUNDS - 1) nearly = CLOSE;
            for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i];
            if (!look(b, D, F, x, t, rows, sources)) break;
            for (i = 0; i < n; i++) {
                double share = fabs(rows[i]) / fmax(fabs(x[i]), 1.0);
                if (!isfinite(share)) break;
                if (share > fast) fast = share;
            }
            if (i < n) break;
            whole = fast * step > 1.0 ? 1.0 / fast : step;
            reach = DEEP_AHEAD * (number % 2 ? NEARER : 1.0) * whole;
            for (side = 1; side <= 3; side++) {
                double on = side * reach;
                for (i = 0; i < n; i++) {
                    point[i] = x[i] + on * rows[i] + 0.5 * on * on * bend[i];
                    if (point[i] < lower[i] || point[i] > upper[i]) break;
                }
                if (i < n) break;
                for (i = 0; i < m; i++) {
                    double shown = 0.1 * uneven(i, turn[i], rates[i], step);
                    b[VALUES][known[i]] = rates[i] + on * turn[i] + 0.5 * on * on * (number % 2 ? -shown : shown);
                }
                if (!look(b, D, F, point, t + on, rows + side * n, sources + side * count)) break;
            }
            if (side <= 3) break;
            /* ``turn`` goes with ``bend``: what the quantities show of the change of that is asked for too. */
            for (i = 0; i < n; i++) {
                double speeds = 0.0;
                for (side = 1; side <= 3; side++) speeds += first[side] * (rows[side * n + i] - rows[i]);
                speeds /= reach;
                point[i] = x[i] + reach * whole * (speeds - bend[i]);
                bend[i] = speeds;
            }
            for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i];
            if (!look(b, D, F, point, t, rows + n, bended)) break;
            for (j = 0; j < m; j++) {
                double here = sources[chain[j]], goes = 0.0, turns = 0.0;
                for (side = 1; side <= 3; side++) {
                    double change = sources[side * count + chain[j]] - here;
                    goes += first[side] * change;
                    turns += second[side] * change;
                }
                off[j] = goes / reach - rates[j];
                bent[j] = turns / (reach * reach) + (bended[chain[j]] - here) / (reach * whole) - turn[j];
            }
            /* Both at once: the rates go with how fast they change, and that goes with them. */
            for (i = 0; i < m; i++) {
                by[i] = 0.0;
                for (j = 0; j < m; j++) by[i] += d->deep_inverse[i * m + j] * bent[j];
            }
            for (i = 0; i < m; i++) for (j = 0; j < m; j++) off[i] += d->reads[i * m + j] * by[j];
            for (i = 0; i < m; i++) {
                changes[i] = 0.0;
                for (j = 0; j < m; j++) changes[i] += d->both[i * m + j] * off[j];
            }
            for (i = 0; i < m; i++) for (j = 0; j < m; j++) bent[i] += d->bends[i * m + j] * changes[j];
            for (i = 0; i < m; i++) {
                by[i] = 0.0;
                for (j = 0; j < m; j++) by[i] += d->deep_inverse[i * m + j] * bent[j];
                turn[i] += by[i];
            }
            found = 1;
            for (i = 0; i < m; i++) {
                double change = changes[i], size, noise = 0.0, far = DEEP_AHEAD * whole;
                rates[i] += change;
                if (!isfinite(rates[i]) || !isfinite(turn[i])) { number = DEEP_ROUNDS; found = 0; break; }
                if (fabs(rates[i]) > largest[i]) largest[i] = fabs(rates[i]);
                size = fmax(fabs(rates[i]), BEFORE * largest[i]);
                if (fabs(by[i]) <= SETTLED * fmax(fabs(turn[i]), fabs(rates[i]) / step)) size = fmax(size, fabs(turn[i]) * step);
                /* Rounding, of the second differences as far as that is nothing in a step. */
                for (j = 0; j < m; j++) noise += d->noise[i * m + j] * ROUNDED_OF(sources[chain[j]], d->rough[chain[j]]);
                noise = fmin(noise / (far * far), nearly * fabs(sources[chain[i]]) / step);
                if (!(fabs(change) <= nearly * size + noise
                      + ROUNDED_OF(sources[chain[i]], d->rough[chain[i]]) / (FARTHEST * whole))) found = 0;
            }
        }
        if (found || fresh) break;
        fresh = 1;
    }
    d->deep_learned = found;
    restore(b, d, d->probed);
    return found;
}

/* How fast each unknown goes just after the sample at ``t``, and how fast that changes. */
static void goes_on(Director *d, const int64_t *D, double t, const double *way, const double *bend)
{
    int64_t i, n = D[D_N];
    for (i = 0; i < n; i++) { d->goes[i] = way[i]; d->goes[n + i] = bend ? bend[i] : 0.0; }
    d->goes_at = t;
}

#include "onward.c"

/* The rates just after a sample at ``t`` into ``rates``; 0 where they are not found. */
static int onward(Director *d, double **b, const int64_t *D, double *F, double t, double step, double close,
                  double *rates)
{
    int64_t m = D[D_CHAINS];
    if (!D[D_LOOKS] || m < 1 || m > RATES || !(step > 0.0) || !isfinite(step)) return 0;
    if (!d->depth && straight(d, b, D, F, t, step, close, rates)) {
        goes_on(d, D, t, d->look + 2 * D[D_N], 0);
        return 1;
    }
    if (!deeper(d, b, D, F, t, step, close, rates)) return 0;
    d->depth = 1;
    goes_on(d, D, t, d->deep + 2 * D[D_N], d->bend);
    return 1;
}

/* Where the step of ``dt`` from the point at ``t`` starts: 2 for ``guess``, where the point goes on from a sample
   at that time, and 1 for the prediction from the last steps. */
static double from_sample(Director *d, double **b, const int64_t *D, double t, double dt)
{
    const double *lower = b[WORK] + D[W_LOWER], *upper = b[WORK] + D[W_UPPER], *way = d->goes, *bend = way + D[D_N];
    double *guess = b[WORK] + D[W_GUESS];
    int64_t i;
    if (d->goes_at != t) return 1.0;
    for (i = 0; i < D[D_N]; i++) {
        guess[i] = d->x0[i] + dt * (way[i] + dt * bend[i]);
        if (!isfinite(guess[i]) || guess[i] < lower[i] || guess[i] > upper[i]) return 1.0;
    }
    return 2.0;
}

/* ``Onward.asked`` and ``answered`` for the controllers that are due at ``t``: whether to work the rates out. */
static int32_t *onward_asked(Director *d, const int64_t *D, const double *F, double t)
{
    int64_t i;
    int32_t *refused, set = 0;
    for (i = 0; i < D[D_SAMPLED] && i < 16; i++) if (sample_due(F, i, t)) set |= 1 << i;
    refused = d->refused + 2 * set;
    if (refused[0] > 1 && ++refused[1] < (1 << (refused[0] < 6 ? refused[0] : 6))) return 0;
    refused[1] = 0;
    return refused;
}

/* The same for the steps by stages, which call it after a sample moved a command: the rates go to where
   the model reads them. Not 0 where Python is to take the result. */
static int model_onward(double **b)
{
    Model *m = (Model *)b[MODEL];
    Director *d = (Director *)m->director;
    const int64_t *D = m->told, *known;
    double rates[RATES], F[F_SIZE];
    int64_t i;
    if (!d || !D) return ERROR;
    F[F_RESIDUAL_CALLS] = 0.0;
    i = onward(d, b, D, F, b[VALUES][D[D_CLOCK]], m->nominal, m->close, rates);
    m->looked += (int64_t)F[F_RESIDUAL_CALLS];
    if (!i) return ERROR;
    known = D + D[T_CHAIN_KNOWN];
    for (i = 0; i < D[D_CHAINS]; i++) b[VALUES][known[i]] = rates[i];
    return OK;
}

/* The two places where Python's ``Switching._probe`` reads and keeps a matrix, for the same kept matrices. */
FF_API void ready_probe_recall(void *given, double **b, const int64_t *D, int k, double t0, double h0)
{
    Director *d = (Director *)given;
    recall_probe(d, b, D, k, t0, h0);
}

FF_API void ready_probe_keep(void *given, double **b, const int64_t *D, int k, double t0, double h0)
{
    Director *d = (Director *)given;
    double *data = copy_model(d, b, D);
    keep_probe(d, b, D, k, t0, h0, data);
    keep(d, b, D, (double)k, data);
}

/* A step begins: what it does to the kept matrices is noted from here on. */
static void note(Director *d)
{
    int k;
    d->changes = 0;
    d->stepping = 1;
    for (k = 0; k < 3; k++) {
        d->probe_time_was[k] = d->probe_time[k]; d->probe_step_was[k] = d->probe_step[k];
        d->probe_mode_was[k] = d->probe_mode[k];
        d->probe_data_was[k] = hold(d->probe_data[k]);
    }
}

/* The step was taken: what its matrices took the place of goes. */
static void settle_notes(Director *d)
{
    int64_t i;
    int k;
    for (i = 0; i < d->changes; i++) let_go(d->was[i]);
    for (k = 0; k < 3; k++) { let_go(d->probe_data_was[k]); d->probe_data_was[k] = 0; }
    d->changes = 0;
    d->stepping = 0;
    forget_old(d);
}

/* After how many samples ``straight_on`` tries again. It takes two evaluations, and what follows where it fails takes
   twenty: only where it failed time after time is it left out for a while. */
static int straight_on_waits(const Director *d) { return d->missed[0] > MISSES ? 8 : 1; }

/* A sample that moves nothing. The commands of the controllers that were due lead to nothing that is worked out
   at this instant, nor to a rate that is read: ``leads.py`` found that in the operations. So the point stays as
   the step left it, and the rates are those that the step left, as at a point where nothing was sampled.

   That holds where the step tells how the model goes on. A step in which a value jumped, or one that was cut
   short at a corner, does not. So the model is looked at once ahead, where the unknowns are if they go on as
   over the step, and three things are asked of it. Each quantity goes on at the rate that the step left, within
   a hundredth of the largest that this rate has been in the run: a rate over a step is that of the model
   somewhere in it, and so near the one at its end only where the rate changes little in a step. An
   integrated State that follows from the unknowns goes on at its own rate, within a tenth of it. And the
   equations without a rate still hold there, as far as an unknown that is a tenth off its way would leave them:
   these two say whether the look is where the model goes, and a value that jumped in the step is far off both.

   The model is evaluated at the point too, with the new commands: what is kept of this time shows them, and no
   quantity whose rate is read nor an integrated State may have moved with them.
   1 where the rates are kept, 0 where they are to be worked out, -1 where the point cannot be evaluated. */
static int straight_on(Director *d, double **b, const int64_t *D, double *F, double t)
{
    double *R = b[VALUES], *work = b[WORK];
    const int64_t *known = D + D[T_CHAIN_KNOWN], *chain = D + D[T_CHAIN_BASE];
    const int64_t *fixed = D + D[T_FIXED], *set = D + D[T_SET], *felt = D + D[T_FELT];
    const double *last = work + D[W_LAST], *prior = work + D[W_PRIOR], *scale = work + D[W_ROW];
    const double *oldest = work + D[W_OLDEST], *inputs = work + D[W_INPUTS], *flags = work + D[W_FLAGS];
    const double *lower = work + D[W_LOWER], *upper = work + D[W_UPPER], *rough = 0;
    int64_t n = D[D_N], m = D[D_CHAINS], count = D[D_BASES], items = D[D_FIXED], i;
    double dt = d->dt, step = F[F_RATE_NOMINAL], fast = 0.0, reach, between;
    double *before = d->bases, *here = before + count, *ahead = here + count, *point = d->point;
    double *rows = d->looked, *there = rows + n, *stored = there + n, *way = stored + n;
    int deep, kept;

    if (m > RATES || d->held_moved || !(dt > 0.0) || !(step > 0.0) || !isfinite(step)) return 0;
    /* Whether a quantity whose rate is read reads a rate itself is known once rates were worked out in this run. */
    if (D[D_SETTLER]) {
        if (!d->whole || !d->whole->there) return 0;
        deep = d->whole->depth; rough = d->whole->rough;
    } else {
        if (!d->learned && !d->deep_learned) return 0;
        deep = d->depth;
        if (d->known_rough) rough = d->rough;
    }
    for (i = 0; i < D[D_SAMPLED]; i++) if (sample_due(F, i, t) && felt[i] < (deep ? 3 : 2)) return 0;
    /* Where the rates were not kept time after time, it is tried again only now and then. */
    if (d->missed[0] > 1 && ++d->missed[1] < straight_on_waits(d)) return 0;
    d->missed[1] = 0;
    /* A rate over a step is about that of its middle; where the rates before the step are not known to be those
       of a step or of its end, they count as the same. */
    between = d->began_kind == 1 ? 0.5 * (dt + d->began_dt) : 0.5 * dt;
    if (!d->began_kind) memcpy(d->began, d->stepped, (size_t)m * sizeof(double));
    for (i = 0; i < n; i++) way[i] = (last[i] - prior[i]) / dt;
    if (D[D_SETTLER] && flags[HAS_OLDER] != 0.0 && inputs[6] > 0.0) {
        /* An integrated State that is an unknown itself went as fast over the step as it goes at its end. The
           other unknowns went as fast as in its middle, and are taken on from that as the step before says. */
        double share = dt / (dt + inputs[6]);
        const int64_t *unknowns = D + D[T_UNKNOWNS];
        int64_t j;
        for (i = 0; i < n; i++) way[i] += share * (way[i] - (prior[i] - oldest[i]) / inputs[6]);
        for (i = 0; i < items; i++) if (set[i])
            for (j = 0; j < n; j++) if (unknowns[j] == fixed[i]) { way[j] = (last[j] - prior[j]) / dt; break; }
    }
    for (i = 0; i < n; i++) {
        if (!isfinite(way[i])) return 0;
        fast = fmax(fast, fabs(way[i]) / fmax(fabs(last[i]), 1.0));
    }
    reach = DEEP_AHEAD * (fast * step > 1.0 ? 1.0 / fast : step);
    for (i = 0; i < n; i++) {
        point[i] = last[i] + reach * way[i];
        if (point[i] < lower[i] || point[i] > upper[i]) return 0;
    }
    /* The rows give the rates themselves. Ahead, with the rates gone on as they changed. */
    context(b, D, -1.0, 1);
    for (i = 0; i < m; i++) R[known[i]] = d->stepped[i] + reach * ((d->stepped[i] - d->began[i]) / between);
    kept = look(b, D, F, point, t + reach, there, ahead);
    for (i = 0; i < items; i++) stored[i] = R[fixed[i]];
    /* And at the point. */
    for (i = 0; i < m; i++) R[known[i]] = d->stepped[i];
    if (!look(b, D, F, last, t, rows, here)) { context(b, D, dt, 1); return -1; }
    context(b, D, dt, 1);
    for (i = 0; kept && i < count; i++) if (!(here[i] == before[i])) kept = 0;
    for (i = 0; kept && i < items; i++) if (!set[i] && !(R[fixed[i]] == d->references[i])) kept = 0;
    for (i = 0; kept && i < m; i++) {
        double now = d->stepped[i], quantity = here[chain[i]];
        double goes = (ahead[chain[i]] - quantity) / reach;
        double allowed = KEPT_WITHIN * fmax(d->peak[i], fabs(goes))
                         + 2.0 * ROUNDED_OF(quantity, rough ? rough[chain[i]] : 0.0) / reach
                         + OF_VECTOR * vector_most(D, d->peak, i);
        if (!(fabs(goes - now) <= allowed)) kept = 0;
    }
    for (i = 0; kept && i < items; i++) if (!set[i]) {
        double goes = (stored[i] - R[fixed[i]]) / reach;
        /* A State that changes by less than a ten-thousandth of itself in a step counts as going that fast. */
        double allowed = LOOKED_WITHIN * fmax(fmax(fabs(goes), fabs(rows[i])), 1.0e-4 * fabs(R[fixed[i]]) / step)
                         + 32.0 * ROUNDED * fabs(R[fixed[i]]) / reach;
        if (!(fabs(goes - rows[i]) <= allowed)) kept = 0;
    }
    /* A way that moves an unknown by less than a ten-thousandth of its size in a step counts as that. */
    fast = fmax(fast, 1.0e-4 / step);
    for (i = items; kept && i < n; i++)
        if (!(fabs(there[i] - rows[i]) <= LOOKED_WITHIN * reach * fast * fabs(scale[i]))) kept = 0;
    d->missed[0] = kept ? 0 : d->missed[0] + 1;
    return kept;
}

/* Put back the matrices a step kept, and the three buffers and the loop's arrays as the step began. */
static int put_back(Director *d, double **b, const int64_t *D, double *F, double why)
{
    int64_t i;
    int k;
    /* From the last to the first, so that a set of commands kept twice ends with what it had first. */
    for (i = d->changes; i-- > 0;) { let_go(d->made[i]->data); d->made[i]->data = d->was[i]; }
    /* Python may make another matrix for the step: what the steps took with this one counts no more. */
    d->fresh_count = 0; d->fresh_sum = 0.0; d->debt = 0.0; d->judging = 0;
    for (k = 0; k < 3; k++) {
        d->probe_time[k] = d->probe_time_was[k]; d->probe_step[k] = d->probe_step_was[k];
        d->probe_mode[k] = d->probe_mode_was[k];
        let_go(d->probe_data[k]);
        d->probe_data[k] = d->probe_data_was[k];
        d->probe_data_was[k] = 0;
    }
    d->changes = 0;
    d->stepping = 0;
    /* Python takes the step, and may leave other rates than a step does. */
    d->left_at = NAN;
    restore(b, d, d->start);
    memcpy(b[WORK] + D[W_MODEL], d->model, (size_t)d->span * sizeof(double));
    history(b, d, D, d->arrays, 1);
    F[F_WHY] = why;
    return 0;
}

/* The end of a step whose point is accepted: what follows where controllers sampled, and the row of the step. */
static int finish(Director *d, double **b, const int64_t *D, double *F, double *row, int sampled)
{
    double *R = b[VALUES], *work = b[WORK];
    const int64_t *unknowns = D + D[T_UNKNOWNS], *targets = D + D[T_CONTROLS];
    const int64_t *modes = D + D[T_MODES], *known = D + D[T_CHAIN_KNOWN];
    int64_t n = D[D_N], m = D[D_M], controls = D[D_CONTROLS], i, at;
    double t_new = d->t_new, rtol = F[F_RTOL], unfinished = d->unfinished;
    double first[64], rates[64];
    int events_in_interval = d->events_in_interval, localized = 0, changed = 0, still, fresh = 0;

    if (sampled) {
        if (entry(b, D[D_COMMANDS]) != 0) return put_back(d, b, D, F, 15);
        for (i = 0; i < controls; i++) {
            /* ``np.allclose`` with a number that is none equal to itself. */
            double a = d->before[i], c = R[targets[i]];
            if (a != a && c != c) continue;
            if (a == c) continue;
            /* A command that no controller holds changed where they sampled: what it leads to is not known. */
            if (!(D + D[T_CONTROL_SAMPLED])[i]) d->held_moved = 1;
            if (!isfinite(a) || !isfinite(c) || !(fabs(a - c) <= 1e-12 + 1e-12 * fabs(c))) changed = 1;
        }
    }
    if (changed) {
        int32_t *asked;
        if (F[F_RATES_ON] != 0.0 && D[D_CHAINS] && D[D_LOOKS]) {
            /* A sample that moves nothing goes straight on. */
            int kept = straight_on(d, b, D, F, t_new);
            if (kept < 0) return put_back(d, b, D, F, 16);
            if (kept) goto known;
        }
        fresh = 1;
        asked = F[F_RATES_ON] != 0.0 && D[D_CHAINS] && D[D_LOOKS] && !D[D_SETTLER] ? onward_asked(d, D, F, t_new) : 0;
        still = 0;
        if (D[D_SETTLER] && F[F_RATES_ON] != 0.0 && D[D_CHAINS]) {
            /* What ``onward`` cannot tell, and an unknown that keeps its value, are Python's. */
            if (!d->asked) return put_back(d, b, D, F, 26);
            if (!settle(d, b, D, F, t_new, d->references, rtol, 1)) return put_back(d, b, D, F, 16);
            still = whole_onward(d, b, D, F, t_new, F[F_RATE_NOMINAL], CLOSE, rtol);
            d->asked[0] = still ? 0 : d->asked[0] + 1;
            if (!still) return put_back(d, b, D, F, 25);
            goto known;
        }
        if (asked) {
            still = onward(d, b, D, F, t_new, F[F_RATE_NOMINAL], CLOSE, rates);
            asked[0] = still ? 0 : asked[0] + 1;
            for (i = 0; still && i < D[D_CHAINS]; i++) R[known[i]] = rates[i];
        }
        if (!settle(d, b, D, F, t_new, d->references, rtol, 0)) return put_back(d, b, D, F, 16);
        for (i = 0; still && i < D[D_CHAINS]; i++) R[known[i]] = rates[i];
        /* ``_rates``: the rates after the change, and the point once more with them. */
        if (F[F_RATES_ON] != 0.0 && !still) {
            int again = 1, round = 0;
            while (again) {
                if (!probe(d, b, D, F, t_new, rtol, rates)) return put_back(d, b, D, F, 17);
                for (i = 0; i < D[D_CHAINS]; i++) R[known[i]] = rates[i];
                for (i = 0; i < n; i++) d->point[i] = R[unknowns[i]];
                if (!settle(d, b, D, F, t_new, d->references, rtol, 0)) return put_back(d, b, D, F, 18);
                /* The point did not move with these rates: they are the rates of the point. Where it
                   does move, Python goes on between the two until they agree. */
                for (i = 0; i < n; i++) if (!(R[unknowns[i]] == d->point[i])) return put_back(d, b, D, F, 23);
                for (i = 0; i < D[D_CHAINS]; i++) R[known[i]] = rates[i];
                again = reads_new_rates(d, b, D, F, rates);
                if (again < 0 || ++round > 8) return put_back(d, b, D, F, 23);
            }
        }
    known:
        localized = 1;
        if (entry(b, D[D_SENSING]) != 0) return put_back(d, b, D, F, 24);
        if (D[D_EVENTS]) {
            if (guards(b, D, first) != 0 || asks(b, D, F, t_new, first, 1) != 0) return put_back(d, b, D, F, 19);
        }
    }
    if (localized) {
        events_in_interval += 1;
        if (events_in_interval > 32) return put_back(d, b, D, F, 21);
    } else if (unfinished == unfinished && t_new >= unfinished - d->tolerance) {
        unfinished = NAN;
        events_in_interval = 0;
    }
    /* Tracked values are read once everything at this time has settled. */
    if (entry(b, D[D_RECORD]) != 0 || (D[D_FULL] && entry(b, D[D_DERIVE]) != 0)) return put_back(d, b, D, F, 22);
    at = 5 + 2 * m;
    for (i = 0; i < D[D_RECORDS]; i++) row[at++] = R[(D + D[T_RECORDS])[i]];
    if (D[D_FULL]) {
        for (i = 0; i < D[D_STORED_VALUES]; i++) row[at++] = R[(D + D[T_STORED_VALUES])[i]];
        for (i = 0; i < D[D_STORED_PREVIOUS]; i++) row[at++] = b[PREVIOUS][(D + D[T_STORED_PREVIOUS])[i]];
        for (i = 0; i < D[D_STORED_SECOND]; i++) row[at++] = b[SECOND][(D + D[T_STORED_SECOND])[i]];
        memcpy(row + at, d->ends, (size_t)(2 * n) * sizeof(double));
    }
    /* The start and the end of the solve, which the steps ahead wrote over. */
    memcpy(work + D[W_START], d->ends, (size_t)n * sizeof(double));
    memcpy(work + D[W_X], d->ends + n, (size_t)n * sizeof(double));
    for (i = 0; i < D[D_MODES]; i++) R[modes[i]] = 0.0;
    F[F_TIME] = t_new; F[F_DT] = d->dt;
    F[F_CALLS] = d->counts[0]; F[F_BUILDS] = d->counts[1]; F[F_ITERATIONS] = d->counts[2];
    F[F_LOCALIZED] = localized; F[F_RESET] = localized;
    F[F_UNFINISHED_OUT] = unfinished; F[F_EVENTS_OUT] = events_in_interval;
    if (D[D_CHAINS] && D[D_CHAINS] <= RATES) {
        /* The rates that the next step begins with: those that this one left, or those worked out after it. */
        for (i = 0; i < D[D_CHAINS]; i++) d->left[i] = R[known[i]];
        d->left_kind = fresh ? 2 : 1; d->left_dt = d->dt; d->left_at = t_new;
    }
    settle_notes(d);
    return 1;
}

/* ``Sequence._samples_between``. */
static double samples_between(double dt, double period)
{
    int64_t least = (int64_t)(dt / period + 1e-9), count;
    if (least < 1) least = 1;
    for (count = least; count <= 10 * least; count++) {
        double steps = dt > 0.0 ? (double)count * period / dt : 1.0;
        if (steps > 0.5 && fabs(steps - floor(steps + 0.5)) <= 1e-9 * steps) return (double)count;
    }
    return (double)least;
}

/* ``Sequence.sample_due`` of sampled Sequence ``i``. */
static int sample_due(const double *F, int64_t i, double time)
{
    const double *sample = F + F_SAMPLES + 3 * i;
    double next;
    if (sample[0] != sample[0]) return 0;
    next = sample[0] + sample[2] * sample[1];
    return fabs(time - next) <= 1e-12 * fmax(1.0, fmax(fabs(next), fabs(time)));
}

/* ``Steps._sampled`` where the library has the law of each controller that is due: each is given
   the time of its sample and what it measured, and its command is held from here. 0 where one of
   them is Python's to call, or gave no finite command: Python then calls them all, as it would. */
static int laws(double **b, const int64_t *D, double *F, double time)
{
    double *R = b[VALUES];
    const int64_t *codes = D + D[T_LAWS], *places = D + D[T_LAW_PLACES], *held = D + D[T_SAMPLE_HELD];
    const int64_t *memories = D + D[T_LAW_MEMORY];
    int64_t i;
    for (i = 0; i < D[D_SAMPLED]; i++)
        if (sample_due(F, i, time) && codes[i] < 0) return 0;
    for (i = 0; i < D[D_SAMPLED]; i++) {
        const double *sample = F + F_SAMPLES + 3 * i;
        if (!sample_due(F, i, time)) continue;
        /* The time of the sample itself, as ``Sequence._sample_from_inputs`` gives it. */
        R[places[2 * i]] = sample[0] + sample[2] * sample[1];
        if (entry(b, codes[i]) != 0) return 0;
    }
    for (i = 0; i < D[D_SAMPLED]; i++) {
        double *memory = R + memories[2 * i];
        int64_t count = memories[2 * i + 1];
        if (!sample_due(F, i, time)) continue;
        if (count > 0) {
            /* What it remembered, for the same note, and what it remembers now; see ``Code._sample_law``. */
            memcpy(memory + 2 * count, memory, (size_t)count * sizeof(double));
            memcpy(memory, memory + count, (size_t)count * sizeof(double));
        }
        /* What it held before, for the note a full history keeps where the command changes. */
        F[F_COMMANDS_BEFORE + i] = held[2 * i] >= 0 ? R[held[2 * i]] : NAN;
        if (held[2 * i] >= 0) R[held[2 * i]] = R[places[2 * i + 1]];
        if (held[2 * i + 1] >= 0) R[held[2 * i + 1]] = R[places[2 * i + 1]];
    }
    return 1;
}

/* The first of ``count`` breakpoints, which are in order, that is after ``time``: a table in time can have thousands. */
static int64_t after(const double *breakpoints, int64_t count, double time)
{
    int64_t low = 0, high = count;
    while (low < high) {
        int64_t middle = low + (high - low) / 2;
        if (breakpoints[middle] > time) high = middle;
        else low = middle + 1;
    }
    return low;
}

/* ``Switching.step``. 1 where the step was taken, and ``row`` holds what the step loop writes of a step;
   0 where it was put back for Python to take. 2 where controllers are due: what each of them measures
   is read, Python runs their laws, and ``ready_step_on`` takes the step on from there. The laws are
   not called from here, so that what stops one of them, as Ctrl-C does, goes the way it goes in Python. */
FF_API int ready_step(void *given, double **b, const int64_t *D, double *F, const double *breakpoints, double *row)
{
    new_turn(b);
    Director *d = (Director *)given;
    double *R = b[VALUES], *work = b[WORK];
    double *inputs = work + D[W_INPUTS], *flags = work + D[W_FLAGS];
    const int64_t *unknowns = D + D[T_UNKNOWNS], *targets = D + D[T_CONTROLS], *sampled = D + D[T_CONTROL_SAMPLED];
    const int64_t *modes = D + D[T_MODES], *fixed = D + D[T_FIXED];
    int64_t n = D[D_N], m = D[D_M], controls = D[D_CONTROLS], i, at, total = 0;
    double t = F[F_T], t_final = F[F_T_FINAL], nominal = F[F_NOMINAL], rtol = F[F_RTOL];
    double unfinished = F[F_UNFINISHED], step_final, target, tolerance, dt_step, t_new, dt, counts[3];
    double first[64], other[64];
    int events_in_interval = (int)F[F_EVENTS_IN_INTERVAL], due = 0, k, found;

    if (D[D_CHAINS] > 64 || controls > d->controls || D[D_SAMPLED] > CONTROLLERS) return 0;
    for (i = 0; i < D[D_EVENTS]; i++) total += (D + D[T_EVENT_SIZES])[i];
    if (total > 64) return 0;
    for (i = F_TIME; i <= F_SETTLE_WORST; i++) F[i] = 0.0;
    d->began_kind = d->left_at == t ? d->left_kind : 0;
    d->began_dt = d->left_dt;
    memcpy(d->began, d->left, RATES * sizeof(double));
    note(d);
    save(b, d, d->start);
    memcpy(d->model, work + D[W_MODEL], (size_t)d->span * sizeof(double));
    history(b, d, D, d->arrays, 0);

    if (unfinished != unfinished || t >= unfinished - 1e-12 * (fabs(t) > 1.0 ? fabs(t) : 1.0)) {
        unfinished = NAN;
        events_in_interval = 0;
    }
    step_final = unfinished != unfinished ? t_final : (unfinished < t_final ? unfinished : t_final);
    /* A sampled controller adds only known times, never a search. */
    for (i = 0; i < D[D_SAMPLED]; i++) {
        const double *sample = F + F_SAMPLES + 3 * i;
        if (sample[0] == sample[0]) {
            double next = sample[0] + sample[2] * sample[1];
            if (next > t && next < step_final) step_final = next;
        }
    }
    target = t + nominal < step_final ? t + nominal : step_final;
    tolerance = 1.0e-12 * fmax(1.0, fmax(fabs(t), fabs(target)));
    if (tolerance < step_final - target && step_final - target <= F[F_SHORTEST]) target = step_final;
    i = after(breakpoints, (int64_t)F[F_BREAKPOINTS], t + tolerance);
    if (i < (int64_t)F[F_BREAKPOINTS] && breakpoints[i] <= target + tolerance)
        target = breakpoints[i] < step_final ? breakpoints[i] : step_final;
    dt_step = target - t;
    if (dt_step <= 0.0) return put_back(d, b, D, F, 1);

    /* ``limit_timestep``: a step that would cross a switch is left to Python, which finds where. */
    if (D[D_EVENTS]) {
        const int64_t *kept = D + D[T_EVENT_GUARDS], *sizes = D + D[T_EVENT_SIZES];
        /* At the accepted point derivatives read the rates its step stored, until the step from it begins. */
        for (i = 0; i < D[D_MODES]; i++) R[modes[i]] = 1.0;
        if (guards(b, D, first) != 0) return put_back(d, b, D, F, 2);
        for (i = 0; i < total; i++) if (!isfinite(first[i])) return put_back(d, b, D, F, 3);
        if (F[F_HAS_GUARDS] != 0.0) {
            double elapsed = t - R[D[D_MEMORY_TIME]];
            if (!(elapsed <= resolution(t, R[D[D_MEMORY_TIME]]))) {
                int finite = 1;
                for (i = 0, at = 0; i < D[D_EVENTS]; i++)
                    for (k = 0; k < sizes[i]; k++, at++) {
                        other[at] = first[at] + (first[at] - R[kept[i] + k]) * dt_step / elapsed;
                        if (!isfinite(other[at])) finite = 0;
                    }
                /* One Sequence whose guards cannot be looked ahead is looked at alone in Python. */
                if (!finite && D[D_EVENTS] > 1) return put_back(d, b, D, F, 4);
                if (finite) {
                    found = asks(b, D, F, t, first, 0);
                    if (found < 0) return put_back(d, b, D, F, 5);
                    if (found == 1 && D[D_EVENTS] > 1) return put_back(d, b, D, F, 6);
                    if (found == 0 && asks(b, D, F, t + dt_step, other, 0) != 0) return put_back(d, b, D, F, 7);
                }
            }
        }
        /* The guards of this point are what the next step looks ahead from. */
        R[D[D_MEMORY_TIME]] = t;
        for (i = 0, at = 0; i < D[D_EVENTS]; i++)
            for (k = 0; k < sizes[i]; k++) R[kept[i] + k] = first[at++];
        F[F_GUARDS_KEPT] = 1.0;
    }
    t_new = t + dt_step < t_final ? t + dt_step : t_final;
    tolerance = 1.0e-12 * fmax(1.0, fmax(fabs(t), fabs(t_final)));
    if (t_final - t_new <= tolerance) t_new = t_final;
    dt = t_new - t;
    /* A command that starts where the step ends acts after it: Python takes that step. */
    {
        const double *starts = breakpoints + (int64_t)F[F_BREAKPOINTS] + 1;
        int64_t count = (int64_t)F[F_STARTS];
        for (i = after(starts, count, t); i < count && starts[i] <= t_new + resolution(starts[i], t_new); i++)
            if (starts[i] > t + resolution(starts[i], t) && fabs(starts[i] - t_new) <= resolution(starts[i], t_new))
                return put_back(d, b, D, F, 27);
        i = after(starts, count, t_new);
        d->next_start = i < count ? starts[i] : INFINITY;
    }

    /* Beside unknowns that are solved for, a sample after which rates are asked for is Python's, which is told at once. */
    if (D[D_SETTLER] && F[F_RATES_ON] != 0.0 && D[D_CHAINS]) {
        for (i = 0; i < D[D_SAMPLED] && !due; i++) due = sample_due(F, i, t_new);
        if (due) {
            d->asked = D[D_LOOKS] ? onward_asked(d, D, F, t_new) : 0;
            /* Where the rates could not be worked out time after time, a sample may still move nothing: it is
               tried here as often as ``straight_on`` tries it. */
            if (!d->asked && (!D[D_LOOKS] || (d->missed[0] > 1 && d->missed[1] + 1 < straight_on_waits(d)))) {
                d->missed[1]++;
                return put_back(d, b, D, F, 26);
            }
        }
        due = 0;
    }

    /* ``_event_step`` */
    for (i = 0; i < n; i++) d->x0[i] = R[unknowns[i]];
    if (D[D_EVENTS]) {
        if (guards(b, D, first) != 0) return put_back(d, b, D, F, 8);
        if (asks(b, D, F, t, first, 1) != 0) return put_back(d, b, D, F, 9);
    }
    {
        /* A step that is cut short takes more iterations by its tolerance, and says nothing of the matrix. */
        int full = !(F[F_STEP_NOMINAL] != 0.0 && dt < ORDINARY * F[F_STEP_NOMINAL]);
        if (full) worn(d, b, D);
        double mode = from_sample(d, b, D, t, dt);
        int solved = attempt_step(b, D, F, t_new, dt, rtol, 0, mode);
        /* ``Switching._ordinary_attempt``: next from the prediction, and then from the point itself. */
        while (solved == 0 && mode != 0.0) {
            mode -= 1.0;
            restore(b, d, d->start);
            if (D[D_EVENTS]) {
                const int64_t *kept = D + D[T_EVENT_GUARDS], *sizes = D + D[T_EVENT_SIZES];
                R[D[D_MEMORY_TIME]] = t;
                for (i = 0, at = 0; i < D[D_EVENTS]; i++)
                    for (k = 0; k < sizes[i]; k++) R[kept[i] + k] = first[at++];
            }
            solved = attempt_step(b, D, F, t_new, dt, rtol, 0, mode);
        }
        if (solved != 1) return put_back(d, b, D, F, 10);
        if (full) wear(d, F);
    }
    counts[0] = F[F_CALLS]; counts[1] = F[F_BUILDS]; counts[2] = F[F_ITERATIONS];
    if (D[D_EVENTS]) {
        if (guards(b, D, first) != 0) return put_back(d, b, D, F, 11);
        if (asks(b, D, F, t_new, first, 1) != 0) return put_back(d, b, D, F, 12);
    }
    /* The row of the step, as far as it is known before the step is accepted. */
    row[0] = t_new; row[1] = dt; row[2] = counts[0]; row[3] = counts[1]; row[4] = counts[2];
    memcpy(row + 5, work + D[W_RESIDUAL], (size_t)m * sizeof(double));
    memcpy(row + 5 + m, work + D[W_ROW], (size_t)m * sizeof(double));
    {
        /* The start and the end of the solve, which the steps ahead will write over. */
        double *keep_start = d->ends;
        int consistent;
        memcpy(keep_start, work + D[W_START], (size_t)n * sizeof(double));
        memcpy(keep_start + n, work + D[W_X], (size_t)n * sizeof(double));

        /* ``_accept`` */
        for (i = 0; i < controls; i++) d->before[i] = R[targets[i]];
        if (entry(b, D[D_COMMIT]) != 0) { return put_back(d, b, D, F, 13); }
        /* A command that is held from step to step has its new value from here on. */
        for (i = 0, d->held_moved = 0; i < controls; i++)
            if (memcmp(d->before + i, R + targets[i], sizeof(double)) != 0) d->held_moved = 1;
        consistent = flags[HAS_PRIOR] != 0.0 && flags[HAS_LAST] != 0.0 && flags[HAS_LAST_DT] != 0.0;
        for (i = 0; consistent && i < n; i++) if (!((work + D[W_LAST])[i] == d->x0[i])) consistent = 0;
        if (consistent) {
            memcpy(work + D[W_OLDEST], work + D[W_PRIOR], (size_t)n * sizeof(double));
            inputs[6] = inputs[4];
        }
        flags[HAS_OLDER] = consistent ? 1.0 : 0.0;
        memcpy(work + D[W_PRIOR], d->x0, (size_t)n * sizeof(double));
        for (i = 0; i < n; i++) (work + D[W_LAST])[i] = R[unknowns[i]];
        flags[HAS_PRIOR] = flags[HAS_LAST] = flags[HAS_LAST_DT] = flags[HAS_LAST_TIME] = 1.0;
        inputs[0] = t_new; inputs[4] = dt; inputs[5] = t_new;
        {
            double *kept = work + D[W_CONTROLS];
            int moved = flags[CONTROLS] == 2.0;
            if (!moved && flags[CONTROLS] == 1.0)
                for (i = 0; i < controls && !moved; i++) {
                    double a = kept[i], c = R[targets[i]], threshold;
                    if (!isfinite(a) || !isfinite(c)) { moved = 1; break; }
                    threshold = sampled[i] ? 0.25 * fmax(1.0, fmax(fabs(a), fabs(c)))
                                           : 0.25 * fmax(fmax(fabs(a), fabs(c)), 1.0e-12);
                    if (fabs(a - c) > threshold) moved = 1;
                }
            if (moved) flags[RECOVERY] = 16.0;
            else if (flags[RECOVERY] > 0.0) flags[RECOVERY] -= 1.0;
            for (i = 0; i < controls; i++) kept[i] = R[targets[i]];
            flags[CONTROLS] = 1.0;
        }
        /* At an accepted point derivatives read the rates the step stored. */
        for (i = 0; i < D[D_MODES]; i++) R[modes[i]] = 1.0;
        if (D[D_CHAINS] <= RATES) for (i = 0; i < D[D_CHAINS]; i++) {
            d->stepped[i] = R[(D + D[T_CHAIN_KNOWN])[i]];
            /* The largest that each rate has been in the run. */
            if (fabs(d->stepped[i]) > d->peak[i]) d->peak[i] = fabs(d->stepped[i]);
        }
        /* ``_sensors``: a condition that is crossed is Python's to act on. */
        if (entry(b, D[D_SENSING]) != 0) return put_back(d, b, D, F, 24);

        for (i = 0; i < D[D_SAMPLED]; i++) {
            const double *sample = F + F_SAMPLES + 3 * i;
            if (sample[0] == sample[0]) {
                double next = sample[0] + sample[2] * sample[1];
                if (fabs(t_new - next) <= 1e-12 * fmax(1.0, fmax(fabs(next), fabs(t_new)))) due = 1;
            }
        }
        d->t_new = t_new; d->dt = dt; d->unfinished = unfinished; d->tolerance = tolerance;
        d->counts[0] = counts[0]; d->counts[1] = counts[1]; d->counts[2] = counts[2];
        d->events_in_interval = events_in_interval;
        if (due) {
            int resting[CONTROLLERS];
            for (i = 0; i < D[D_FIXED]; i++) d->references[i] = R[fixed[i]];
            for (i = 0; i < controls; i++) d->before[i] = R[targets[i]];
            /* The quantities whose rates are read, before the commands change; see ``straight_on``. */
            if (F[F_RATES_ON] != 0.0 && D[D_CHAINS] && !bases(b, D, d->bases)) d->held_moved = 1;
            /* The matrix in use belongs to the commands that end here. */
            keep(d, b, D, 0.0, copy_model(d, b, D));
            /* ``_samples``: what each controller measures. */
            F[F_TIME] = t_new;
            if (entry(b, D[D_SAMPLING]) != 0) return put_back(d, b, D, F, 14);
            {
                /* Asked before the commands change, as what the laws are given is. */
                const int64_t *active = D + D[T_LAW_ACTIVE];
                for (i = 0; i < D[D_SAMPLED]; i++) resting[i] = active[i] >= 0 && R[active[i]] == 0.0;
            }
            if (!laws(b, D, F, t_new)) return 2;
            found = finish(d, b, D, F, row, 1);
            /* Each controller that was due is on to its next sample, once the step is kept. */
            if (found == 1) {
                F[F_SAMPLE_TAKEN] = 1.0;
                for (i = 0; i < D[D_SAMPLED]; i++)
                    if (sample_due(F, i, t_new)) {
                        /* ``Sequence._index_after``: one that is switched off is asked about once in each ``dt``. */
                        double *sample = F + F_SAMPLES + 3 * i;
                        double every = resting[i] ? samples_between(F[F_NOMINAL], sample[1]) : 1.0;
                        sample[2] = (floor(sample[2] / every) + 1.0) * every;
                    }
            }
            return found;
        }
    }
    return finish(d, b, D, F, row, 0);
}

/* The step that ``ready_step`` left at 2 goes on: ``ran`` is 1 where Python ran the laws of the controllers
   that were due and gave each its command, and 0 where it could not, which puts the step back. */
FF_API int ready_step_on(void *given, double **b, const int64_t *D, double *F, double *row, int ran)
{
    new_turn(b);
    Director *d = (Director *)given;
    if (!d->stepping) return 0;
    if (!ran) return put_back(d, b, D, F, 14);
    return finish(d, b, D, F, row, 1);
}

/* Places in ``G``: where the step loop keeps its stops, its table and what it gives back, how wide and
   how long its table is, how many rows ``out`` has room for, whether the next step is a plain one, and
   after how many rows the run is handed over where no step is left unfinished. */
enum { G_STOPS, G_TABLE, G_OUTPUTS, G_STARTS, G_WIDTH, G_CAPACITY, G_ROOM, G_PLAIN, G_LEFT };
/* Places in ``totals``, what ``ready_go`` leaves. */
enum { GT_ROWS, GT_RESIDUALS, GT_BUILDS, GT_TAKEN, GT_ATTEMPTS, GT_RESIDUAL_CALLS, GT_BUILDS_TOTAL, GT_SOLVED,
       GT_SETTLES, GT_LAST_TAKEN, GT_STEP, GT_PLAIN, GT_SAMPLES, GT_SETTLE_CALLS, GT_SIZE };
/* Why ``ready_go`` gave back: the run is at its end, ``out`` is full, the step loop stopped with an
   error, or the step at ``F[F_T]`` is Python's to finish, with what ``ready_step`` gave in ``totals``. */
enum { GO_END, GO_ROOM, GO_FAILED, GO_STEP };

/* ``Lane._stops``: the next breakpoints and samples, which a plain step from ``now`` must not cross. */
static void stops_from(const int64_t *D, const double *F, const double *breakpoints, double now, double *stops)
{
    double ahead[4 + CONTROLLERS], tolerance = 1.0e-12 * fmax(1.0, fabs(now)), value;
    int64_t count = (int64_t)F[F_BREAKPOINTS], i, j, found = 0;
    for (i = after(breakpoints, count, now - tolerance); i < count && found < 4; i++) ahead[found++] = breakpoints[i];
    for (i = 0; i < D[D_SAMPLED]; i++) {
        const double *sample = F + F_SAMPLES + 3 * i;
        if (sample[0] == sample[0]) ahead[found++] = sample[0] + sample[2] * sample[1];
    }
    for (i = 1; i < found; i++) {
        value = ahead[i];
        for (j = i; j > 0 && ahead[j - 1] > value; j--) ahead[j] = ahead[j - 1];
        ahead[j] = value;
    }
    for (i = 0; i < 4; i++) stops[i] = i < found ? ahead[i] : INFINITY;
}

/* Whether the step loop would stop before its first step from ``inputs[0]`` because a stop lies inside
   it, as ``stepping.run`` decides it: then the loop is not called, which would only copy its arrays. */
static int stopped_at_once(const double *inputs, const double *stops)
{
    double now = inputs[0], t_final = inputs[1], target = now + inputs[2], tolerance;
    int i;
    if (t_final < target) target = t_final;
    tolerance = 1.0e-12 * fmax(1.0, fmax(fabs(now), fabs(target)));
    for (i = 0; i < 4; i++)
        if (stops[i] > now + tolerance && stops[i] <= target + tolerance) return 1;
    return 0;
}

/* ``Lane._compiled_steps`` without Python between its parts: runs of plain steps, and between them
   the steps that end at a breakpoint or a sample, until a step needs Python. ``F`` is filled as for
   ``ready_step``. The rows of the steps go to ``out``, and after its ``G[G_ROOM]`` rows, whether the
   consistency solve was the last evaluation of each. After those, in a full history, one note for each
   step in which controllers sampled and the commands did not change, ``totals[GT_SAMPLES]`` of them:
   its row, then for each sampled controller the command it held before, its index before and after. */
FF_API int ready_go(void *given, double **b, const int64_t *D, double *F, const double *breakpoints, double *row,
                    const int64_t *G, double *out, double *totals)
{
    new_turn(b);
    Director *d = (Director *)given;
    double *R = b[VALUES], *work = b[WORK], *inputs = work + D[W_INPUTS];
    const double *table = work + G[G_TABLE], *outputs = work + G[G_OUTPUTS];
    const int64_t *steps = D + D[T_STEPS];
    int64_t width = G[G_WIDTH], capacity = G[G_CAPACITY], room = G[G_ROOM], row_width = D[D_ROW_WIDTH];
    int64_t k = 0, i, count, notes = 0, wide = 1 + 3 * D[D_SAMPLED];
    const int64_t *held = D + D[T_SAMPLE_HELD];
    double *marks = out + room * row_width, *sampled = marks + room, was[CONTROLLERS];
    int plain = (int)G[G_PLAIN], taken, status;

    for (i = 0; i < GT_SIZE; i++) totals[i] = 0.0;
    for (;;) {
        if (k + capacity + 1 > room || (k >= G[G_LEFT] && F[F_UNFINISHED] != F[F_UNFINISHED])) {
            status = GO_ROOM;
            break;
        }
        if (plain && !stopped_at_once(inputs, work + G[G_STOPS])) {
            /* What a run that stops with an error is put back to. */
            save(b, d, d->run);
            if (loop_run(b) != 0) { restore(b, d, d->run); status = GO_FAILED; break; }
            count = (int64_t)outputs[0];
            totals[GT_RESIDUALS] += outputs[2];
            totals[GT_BUILDS] += outputs[3];
            for (i = 0; i < count; i++, k++) {
                memcpy(out + k * row_width, table + i * width, (size_t)row_width * sizeof(double));
                marks[k] = 0.0;
            }
            if (count) totals[GT_LAST_TAKEN] = 0.0;
            if (count && D[D_CHAINS] && D[D_CHAINS] <= RATES) {
                /* The rates that the last of these steps left; see ``straight_on``. */
                const int64_t *known = D + D[T_CHAIN_KNOWN];
                for (i = 0; i < D[D_CHAINS]; i++) d->left[i] = R[known[i]];
                d->left_kind = 1; d->left_dt = table[(count - 1) * width + 1]; d->left_at = inputs[0];
            }
            /* The table was full: the steps go on. */
            if ((int)outputs[1] == 1) continue;
        }
        if (!(inputs[0] < F[F_T_FINAL])) { status = GO_END; break; }
        F[F_T] = inputs[0];
        for (i = 0; i < D[D_SAMPLED]; i++) was[i] = F[F_SAMPLES + 3 * i + 2];
        taken = ready_step(given, b, D, F, breakpoints, row);
        /* Python writes the note of a full history where commands changed, or what a law remembers. */
        if (taken != 1 || (D[D_FULL] && (F[F_LOCALIZED] != 0.0 || (D[D_MEMORIES] && F[F_SAMPLE_TAKEN] != 0.0)))) {
            totals[GT_STEP] = taken;
            status = GO_STEP;
            break;
        }
        if (D[D_FULL] && F[F_SAMPLE_TAKEN] != 0.0) {
            /* A full history keeps what the controllers held before a sample, even where the
               commands did not change: the points before it restore the earlier clocks. */
            double *note = sampled + notes++ * wide;
            note[0] = (double)k;
            for (i = 0; i < D[D_SAMPLED]; i++) {
                double index = F[F_SAMPLES + 3 * i + 2];
                note[1 + 3 * i] = index != was[i] ? F[F_COMMANDS_BEFORE + i]
                                                  : R[held[2 * i] >= 0 ? held[2 * i] : held[2 * i + 1]];
                note[2 + 3 * i] = was[i];
                note[3 + 3 * i] = index;
            }
        }
        totals[GT_TAKEN] += 1.0;
        totals[GT_ATTEMPTS] += F[F_ATTEMPTS];
        totals[GT_RESIDUAL_CALLS] += F[F_RESIDUAL_CALLS];
        totals[GT_BUILDS_TOTAL] += F[F_BUILDS_TOTAL];
        totals[GT_SOLVED] += F[F_SOLVED];
        totals[GT_SETTLES] += F[F_SETTLES];
        totals[GT_SETTLE_CALLS] += F[F_SETTLE_CALLS];
        memcpy(out + k * row_width, row, (size_t)row_width * sizeof(double));
        marks[k++] = F[F_SETTLED];
        totals[GT_LAST_TAKEN] = 1.0;
        F[F_UNFINISHED] = F[F_UNFINISHED_OUT];
        F[F_EVENTS_IN_INTERVAL] = F[F_EVENTS_OUT];
        /* The guards of the point are in the buffers, which the next step looks ahead from, unless
           commands changed: ``reset_prediction``. With no guards to look ahead from, no step is plain. */
        if (D[D_EVENTS]) F[F_HAS_GUARDS] = F[F_RESET] != 0.0 ? 0.0 : 1.0;
        /* ``Lane._plain_next``: a step a switch left unfinished is finished first. */
        plain = F[F_UNFINISHED] != F[F_UNFINISHED] && (!D[D_EVENTS] || F[F_HAS_GUARDS] != 0.0);
        /* A switch that was just taken decides the times its function is asked at. */
        for (i = 0; plain && i < D[D_EVENTS]; i++) {
            double switched = F[F_RIGHT_LIMITS + 2 * i];
            if (switched >= row[0] - resolution(row[0], switched)) plain = 0;
        }
        if (plain) {
            stops_from(D, F, breakpoints, row[0], work + G[G_STOPS]);
            {
                const double *starts = breakpoints + (int64_t)F[F_BREAKPOINTS] + 1;
                int64_t count = (int64_t)F[F_STARTS], next = after(starts, count, row[0] - 1.0e-12 * fmax(1.0, fabs(row[0])));
                for (i = 0; i < 8; i++) (work + G[G_STARTS])[i] = next + i < count ? starts[next + i] : INFINITY;
            }
            /* Components read the step size the loop takes. */
            for (i = 0; i < D[D_STEPS]; i++) R[steps[i]] = F[F_NOMINAL];
        }
    }
    totals[GT_ROWS] = (double)k;
    totals[GT_PLAIN] = plain;
    totals[GT_SAMPLES] = (double)notes;

    return status;
}
