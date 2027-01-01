/* ``Solvers/transient/onward.py`` for a model in which unknowns are solved for, and what is asked before a
   point is made consistent: which unknowns keep their value (``carried.py``). ``director.c`` includes this.
   Matrices lie row by row, and the names are those of ``Onward``. */

#define SHIFT_BY 1.0e-7
#define WHOLE_ROUNDS 6
#define LOOSER 30.0
#define FLOOR 1.0e-2
#define PART 0.1
#define BUMP 1.0e-3                         /* of ``carried`` */
#define ASK_STEP 6.055454452393343e-06      /* ``carried._STEP`` */

static double *share(double **at, int64_t count) { double *found = *at; *at += count; return found; }

/* ``into`` = ``a`` times ``v``, or that added to it: ``rows`` by ``columns``, of a matrix ``wide`` across. */
static void apply(const double *a, int64_t wide, int64_t rows, int64_t columns, const double *v, double *into, int add)
{
    int64_t i, j;
    for (i = 0; i < rows; i++) {
        /* Four sums at a time: one alone waits for each addition before the next. */
        double sum = 0.0, second = 0.0, third = 0.0, fourth = 0.0;
        const double *row = a + i * wide;
        for (j = 0; j + 4 <= columns; j += 4) {
            sum += row[j] * v[j]; second += row[j + 1] * v[j + 1];
            third += row[j + 2] * v[j + 2]; fourth += row[j + 3] * v[j + 3];
        }
        for (; j < columns; j++) sum += row[j] * v[j];
        sum = (sum + second) + (third + fourth);
        into[i] = add ? into[i] + sum : sum;
    }
}

/* ``c`` = ``a`` (rows by inner) times ``b`` (inner by columns) */
static void product(const double *a, const double *b, double *c, int64_t rows, int64_t inner, int64_t columns)
{
    int64_t i, j, k;
    for (i = 0; i < rows * columns; i++) c[i] = 0.0;
    for (i = 0; i < rows; i++) for (k = 0; k < inner; k++) {
        double by = a[i * inner + k];
        if (by != 0.0) for (j = 0; j < columns; j++) c[i * columns + j] += by * b[k * columns + j];
    }
}

static int all_finite(const double *a, int64_t count)
{
    int64_t i;
    for (i = 0; i < count; i++) if (!isfinite(a[i])) return 0;
    return 1;
}

static void whole_free(Director *d)
{
    if (d->whole) { free(d->whole->room); free(d->whole->own); free(d->whole->free); free(d->whole); }
    d->whole = 0;
}

static Whole *whole_of(Director *d, const int64_t *D)
{
    Whole *w = d->whole;
    int64_t n = D[D_N], m = D[D_CHAINS], s = n + m, count = D[D_BASES];
    double *at;
    if (w && w->n == n && w->m == m && w->count == count) return w;
    whole_free(d);
    d->whole = w = (Whole *)calloc(1, sizeof(Whole));
    if (!w) return 0;
    w->n = n; w->m = m; w->count = count;
    w->room = at = room(3 * s * s + n * n + 4 * s * m + n * m + s * n + 3 * m * n + s * m + 3 * n + 2 * m
                        + 7 * n + 7 * m + 4 * (2 * n + count) + 3 * s + count + m);
    w->own = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    w->free = (char *)calloc((size_t)(n + 1), 1);
    if (!at || !w->own || !w->free) { whole_free(d); return 0; }
    w->inverse = share(&at, s * s); w->both = share(&at, s * s); w->changes = share(&at, s * s);
    w->settle = share(&at, n * n);
    w->reads = share(&at, s * m); w->follow[0] = share(&at, s * m); w->follow[1] = share(&at, s * m);
    w->direct = share(&at, s * m);
    w->moves = share(&at, n * m); w->bends = share(&at, s * n);
    w->shifts[0] = share(&at, m * n); w->shifts[1] = share(&at, m * n); w->seen = share(&at, m * n);
    w->noise = share(&at, s * m);
    w->way = share(&at, n); w->bend = share(&at, n); w->point = share(&at, n);
    w->turn = share(&at, m); w->allowed = share(&at, m);
    w->x = share(&at, n); w->goes_on = share(&at, n); w->bent_on = share(&at, n); w->off = share(&at, n);
    w->start = share(&at, n); w->ahead = share(&at, n); w->scale = share(&at, n); w->other = share(&at, s);
    w->turning = share(&at, m); w->largest = share(&at, m); w->shown = share(&at, m); w->close = share(&at, m);
    w->size = share(&at, m); w->begun = share(&at, m); w->held = share(&at, m);
    w->rows = share(&at, 4 * n); w->places = share(&at, 4 * n); w->quantities = share(&at, 4 * count);
    w->by = share(&at, s); w->bent = share(&at, s);
    w->rough = share(&at, count); w->round = share(&at, m);
    return w;
}

/* The consistency rows at the unknowns ``x`` into ``rows``, with the rates of the buffers. 0 where they are none. */
static int held_rows(double **b, const int64_t *D, double *F, const double *x, double *rows)
{
    memcpy(b[X], x, (size_t)D[D_N] * sizeof(double));
    F[F_SETTLE_CALLS] += 1.0;
    if (entry(b, D[D_PLAIN]) != 0) return 0;
    memcpy(rows, b[HELD_OUT], (size_t)D[D_HELD_ROWS] * sizeof(double));
    return 1;
}

/* ``Switching._asked`` and ``carried.kept_values``: 0 where every unknown that is solved for moves in the
   consistency solve at hand, 1 where one keeps its value, which is Python's then, or it cannot be found. */
static int asked_kept(Director *d, double **b, const int64_t *D, double *F)
{
    const int64_t *unknowns = D + D[T_UNKNOWNS], *known = D + D[T_CHAIN_KNOWN], *chain = D + D[T_CHAIN_BASE];
    const int64_t *row = D + D[T_PAIR_ROWS], *column = D + D[T_PAIR_COLUMNS];
    const double *upper = b[WORK] + D[W_UPPER];
    double span = F[F_RATE_NOMINAL] * F[F_PROBE_FRACTION];
    int64_t n = D[D_N], m = D[D_CHAINS], pairs = D[D_PAIRS], count = D[D_BASES], held = D[D_HELD_ROWS], i, q, reading = 0;
    double *work, *x, *trial, *rows, *moved, *direct, *through, *start, *found, *rates, *steps;
    int result = 1, spread;
    if (!pairs || !m || !(F[F_RATE_NOMINAL] != 0.0)) return 0;
    if (!all_finite(&span, 1)) return 1;
    work = room(2 * n + 4 * held + 2 * count + m + pairs);
    if (!work) return 1;
    x = share(&work, n); trial = share(&work, n); rows = share(&work, held); moved = share(&work, held);
    direct = share(&work, held); through = share(&work, held); start = share(&work, count);
    found = share(&work, count); rates = share(&work, m); steps = share(&work, pairs);
    work = x;
    save(b, d, d->probed);
    for (i = 0; i < n; i++) x[i] = b[VALUES][unknowns[i]];
    for (i = 0; i < m; i++) rates[i] = b[VALUES][known[i]];
    if (!held_rows(b, D, F, x, rows)) { result = 0; goto over; }
    if (!all_finite(rows, held)) { result = 0; goto over; }
    if (!bases(b, D, start)) goto over;
    for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i] + BUMP * (fabs(rates[i]) + 1.0);
    spread = held_rows(b, D, F, x, moved) && all_finite(moved, held);
    for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i];
    for (q = 0; q < pairs; q++) if (!spread || moved[row[q]] != rows[row[q]]) {
        double step = ASK_STEP * fmax(fabs(x[column[q]]), 1.0);
        steps[q] = x[column[q]] + step > upper[column[q]] ? -step : step;
        reading++;
    }
    if (reading > 1 && !d->apart) {
        /* ``carried.apart``: all of them at once, where it was so the last time. */
        int64_t seed = 1;
        int same = 1;
        memcpy(trial, x, (size_t)n * sizeof(double));
        for (q = 0; q < pairs; q++) {
            seed = 48271 * seed % 2147483647;
            if (steps[q] != 0.0) trial[column[q]] += steps[q] * (0.5 + 0.5 * ((double)seed / 2147483647.0));
        }
        if (!held_rows(b, D, F, trial, direct)) same = 0;
        else {
            if (!bases(b, D, found)) goto over;
            for (i = 0; i < count; i++) if (found[i] != start[i]) same = 0;
        }
        d->apart = !same;
        if (same) reading = 0;
    } else if (reading > 1 && ++d->skipped >= 8) {
        d->skipped = 0;
        d->apart = 0;
    }
    for (q = 0; reading && q < pairs; q++) {
        int any = 0;
        if (steps[q] == 0.0) continue;
        memcpy(trial, x, (size_t)n * sizeof(double));
        trial[column[q]] += steps[q];
        if (!held_rows(b, D, F, trial, direct) || !isfinite(direct[row[q]])) continue;
        if (!bases(b, D, found)) goto over;
        for (i = 0; i < count; i++) if (found[i] - start[i] != 0.0) any = 1;
        if (!any) continue;
        for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i] + (found[chain[i]] - start[chain[i]]) / span;
        spread = held_rows(b, D, F, x, through);
        for (i = 0; i < m; i++) b[VALUES][known[i]] = rates[i];
        if (!spread || !isfinite(through[row[q]])) continue;
        if (fabs(through[row[q]] - rows[row[q]]) > fabs(direct[row[q]] - rows[row[q]])) goto over;
    }
    result = 0;
over:
    restore(b, d, d->probed);
    free(work);
    return result;
}

/* The model at ``x`` with ``rates``: its rows, where they say the unknowns are, and the quantities. */
static int seen_at(double **b, const int64_t *D, double *F, const double *x, double time, const double *rates,
                   double *rows, double *places, double *quantities)
{
    const int64_t *known = D + D[T_CHAIN_KNOWN], *stored = D + D[T_FIXED];
    int64_t i;
    for (i = 0; i < D[D_CHAINS]; i++) b[VALUES][known[i]] = rates[i];
    if (!look(b, D, F, x, time, rows, quantities)) return 0;
    for (i = 0; i < D[D_N]; i++) places[i] = i < D[D_FIXED] ? b[VALUES][stored[i]] : rows[i];
    return 1;
}

/* ``Onward.leaves`` */
static int leaves(const Whole *w, int depth, const double *moved, const double *x)
{
    int64_t i, j;
    for (i = 0; i < w->n; i++) if (!(fabs(moved[i]) <= SHIFT_BY * fmax(fabs(x[i]), 1.0))) return 0;
    for (i = 0; i < w->m; i++) {
        double sum = 0.0;
        for (j = 0; j < w->n; j++) sum += w->shifts[depth][i * w->n + j] * moved[j];
        if (!(fabs(sum) <= PART * w->allowed[i])) return 0;
    }
    return 1;
}

/* ``Onward._look`` */
static int whole_look(Whole *w, double **b, const int64_t *D, double *F, double t, double step, const double *x,
                      const double *rates)
{
    const int64_t *chain = D + D[T_CHAIN_BASE];
    int64_t n = w->n, m = w->m, s = n + m, fixed = D[D_FIXED], i, j;
    double *goes = w->rows, *rows = goes + n, *places = w->places, *found = places + n;
    double *quantities = w->quantities, *others = quantities + w->count, *changes = w->changes, *direct = w->direct;
    double *work, *held, *other;
    int made = 0, k;

    if (!seen_at(b, D, F, x, t, rates, goes, places, quantities)) return 0;
    if (!rough_at(b, D, F, t, step, x, rates, goes, quantities, w->rough)) return 0;
    memset(changes, 0, (size_t)(s * s) * sizeof(double));
    memset(direct, 0, (size_t)(s * m) * sizeof(double));
    work = room(3 * s * s);
    if (!work) return 0;
    held = work + s * s; other = held + s * s;       /* ``held`` is ``bends`` first */
    memcpy(w->ahead, x, (size_t)n * sizeof(double));
    memcpy(w->turning, rates, (size_t)m * sizeof(double));
    for (j = 0; j < s; j++) {
        double *one = j < n ? w->ahead + j : w->turning + (j - n), was = *one, by;
        *one = was + SHIFT_BY * fmax(fabs(was), 1.0);
        by = *one - was;
        if (!seen_at(b, D, F, w->ahead, t, w->turning, rows, found, others)) goto over;
        *one = was;
        for (i = 0; i < n; i++) {
            double faster = i < fixed ? (rows[i] - goes[i]) / by : 0.0, moved = (found[i] - places[i]) / by;
            if (j < n) { changes[i * s + j] = moved; held[i * n + j] = faster; }
            else { changes[i * s + j] = -faster; direct[i * m + j - n] = -moved; }
        }
        for (i = 0; i < m; i++) {
            double moved = (others[chain[i]] - quantities[chain[i]]) / by;
            if (j < n) changes[(n + i) * s + j] = -moved;
            else direct[(n + i) * m + j - n] = moved;
        }
    }
    for (i = n; i < s; i++) for (j = n; j < s; j++) changes[i * s + j] = i == j ? 1.0 : 0.0;
    if (!all_finite(changes, s * s) || !all_finite(direct, s * m)) goto over;
    for (i = 0; i < m; i++) for (j = 0; j < n; j++) w->seen[i * n + j] = fabs(changes[(n + i) * s + j]);
    /* The integrated States that are an unknown themselves. */
    for (i = 0; i < n; i++) {
        int64_t count = 0, at = -1;
        w->own[i] = -1;
        for (j = 0; i < fixed && j < n; j++) if (changes[i * s + j] != 0.0) { count++; at = j; }
        if (count == 1 && fabs(changes[i * s + at] - 1.0) < 1.0e-6) w->own[i] = at;
    }
    for (i = 0; i < n; i++) memcpy(work + i * n, changes + i * s, (size_t)n * sizeof(double));
    if (!inverted(work, w->settle, n) || !inverted(changes, w->inverse, s)) goto over;
    /* The rows of ``held`` below the first ``n`` are nothing. */
    product(w->inverse, held, w->bends, s, s, n);
    product(w->inverse, direct, w->reads, s, s, m);
    product(w->settle, direct, w->moves, n, n, m);
    product(w->reads, w->bends + n * n, work, s, m, n);
    for (i = 0; i < s; i++) for (j = 0; j < s; j++) changes[i * s + j] = (i == j ? 1.0 : 0.0) - (j < n ? work[i * n + j] : 0.0);
    if (!inverted(changes, w->both, s)) goto over;
    for (k = 0; k < 2; k++) {
        double *through = held;
        if (k) product(w->both, w->bends, through, s, s, n);
        else memcpy(through, w->bends, (size_t)(s * n) * sizeof(double));
        memcpy(w->shifts[k], through + n * n, (size_t)(m * n) * sizeof(double));
        product(through, w->moves, work, s, n, m);
        for (i = 0; i < m; i++) for (j = 0; j < m; j++) other[i * m + j] = (i == j ? 1.0 : 0.0) - work[(n + i) * m + j];
        if (!inverted(other, changes, m)) goto over;
        product(work, changes, w->follow[k], s, m, m);
        if (!all_finite(w->follow[k], s * m)) goto over;
    }
    for (i = 0; i < m; i++) for (j = 0; j < m; j++) work[i * m + j] = w->inverse[(n + i) * s + n + j];
    product(w->reads, work, held, s, m, m);
    product(w->both, held, w->noise, s, s, m);
    for (i = 0; i < s * m; i++) w->noise[i] = fabs(w->noise[i]);
    w->any_free = 0;
    for (i = 0; i < n; i++) {
        double second = 0.0;
        for (j = 0; j < m; j++) second += fabs(w->moves[i * m + j]) * uneven(j, rates[j], quantities[chain[j]], step);
        w->free[i] = second > 1.0e-9 * fmax(fabs(x[i]), 1.0) / step;
        if (w->free[i]) w->any_free = 1;
    }
    for (i = 0; i < n; i++) w->way[i] = w->bend[i] = 0.0;
    w->turned = 0;
    made = 1;
over:
    free(work);
    return made;
}

/* ``Onward._of_vectors``: the part of a vector that is next to nothing beside its others. */
static void of_vectors(Whole *w, const int64_t *D, const double *x, const double *quantities, const int64_t *chain,
                       int depth, double whole, double step)
{
    int64_t n = w->n, m = w->m, s = n + m, i, j;
    double sources[RATES], floors[RATES], found[RATES], far = DEEP_AHEAD * whole;
    int any = 0;
    if (m > RATES) return;
    for (i = 0; i < m; i++) sources[i] = fabs(quantities[chain[i]]);
    for (i = 0; i < m; i++) {
        floors[i] = OF_VECTOR * vector_most(D, w->largest, i) + ROUNDED * vector_most(D, sources, i) / step;
        if (floors[i] > w->allowed[i]) any = 1;
        else floors[i] = w->allowed[i];
    }
    if (!any) return;
    for (i = 0; i < n; i++) {
        w->ahead[i] = ROUNDED * fmax(fabs(x[i]), 1.0) / step;
        if (depth) for (j = 0; j < m; j++) w->ahead[i] += w->noise[i * m + j] * w->round[j] / (far * far);
    }
    for (j = 0; j < m; j++) {
        double most = floors[j];
        for (i = 0; i < n; i++) {
            double leads = fabs(w->inverse[i * s + n + j]);
            if (leads > 0.0) most = fmin(most, w->ahead[i] / leads);
        }
        for (i = 0; i < m; i++) {
            double carries = fabs(w->inverse[(n + i) * s + n + j]);
            if (i != j && carries > 0.0) most = fmin(most, floors[i] / carries);
        }
        found[j] = most;
    }
    for (j = 0; j < m; j++) w->allowed[j] = fmax(w->allowed[j], found[j]);
}

/* ``Onward._solved`` from ``w->x`` and ``w->begun``: the rates into ``rates`` and the unknowns into ``w->point``. */
static int whole_solved(Whole *w, double **b, const int64_t *D, double *F, double t, double step, double close,
                        int depth, double *rates)
{
    static const double firsts[2][4] = {{-1.5, 2.0, -0.5, 0.0}, {-11.0 / 6.0, 3.0, -1.5, 1.0 / 3.0}};
    static const double seconds[4] = {2.0, -5.0, 4.0, -1.0};
    const int64_t *chain = D + D[T_CHAIN_BASE];
    const double *first = firsts[depth], *lower = b[WORK] + D[W_LOWER], *upper = b[WORK] + D[W_UPPER];
    int64_t n = w->n, m = w->m, s = n + m, count = w->count, fixed = D[D_FIXED], i;
    double *x = w->point, *way = w->goes_on, *bend = w->bent_on, *turn = w->turning, *off = w->off;
    double *goes = w->rows, *places = w->places, *quantities = w->quantities, *by = w->by, *bent = w->bent, *right = w->other;
    double ahead = depth ? DEEP_AHEAD : AHEAD;
    /* The way goes on from the last sample, for one step at most. */
    double since = fmin(fmax(t - w->at, 0.0), step);
    int number, side, points = depth ? 4 : 3, turned = w->turned;

    memcpy(x, w->x, (size_t)n * sizeof(double));
    for (i = 0; i < n; i++) way[i] = w->way[i] + since * w->bend[i];
    memcpy(bend, w->bend, (size_t)n * sizeof(double));
    memcpy(turn, w->turn, (size_t)m * sizeof(double));
    for (i = 0; i < m; i++) w->largest[i] = fabs(rates[i] = w->begun[i]);
    for (number = 0; number < WHOLE_ROUNDS; number++) {
        double fast = 0.0, whole, reach;
        int done = 1, rounded = 0;
        double carried = 0.0;
        if (depth && number == FEW) close = fmin(NEARLY * close, CLOSE);
        else if (depth && number == WHOLE_ROUNDS - 1) close = CLOSE;
        if (!seen_at(b, D, F, x, t, rates, goes, places, quantities)) return 0;
        if (!number) memcpy(w->start, places, (size_t)n * sizeof(double));
        else if (w->any_free) {
            int any = 0;
            for (i = 0; i < n; i++) w->ahead[i] = w->start[i] - places[i];
            apply(w->settle, n, n, n, w->ahead, off, 0);
            for (i = 0; i < n; i++) { if (!isfinite(off[i])) return 0; if (off[i] != 0.0) any = 1; }
            if (any && !leaves(w, depth, off, x)) {
                for (i = 0; i < n; i++) x[i] = fmin(fmax(x[i] + off[i], lower[i]), upper[i]);
                if (!seen_at(b, D, F, x, t, rates, goes, places, quantities)) return 0;
            }
        }
        for (i = 0; i < fixed; i++) if (w->own[i] >= 0) way[w->own[i]] = goes[i];
        for (i = 0; i < n; i++) {
            if (!isfinite(way[i])) return 0;
            fast = fmax(fast, fabs(way[i]) / fmax(fabs(x[i]), 1.0));
        }
        whole = fast > 0.0 ? fmin(step, 1.0 / fast) : step;
        reach = ahead * whole;
        for (i = 0; i < m; i++) w->shown[i] = uneven(i, rates[i], quantities[chain[i]], step);
        if (depth) {
            if (!turned) memcpy(turn, w->shown, (size_t)m * sizeof(double));
            turned = 1;
            for (i = 0; i < m; i++) w->shown[i] = 0.1 * uneven(i, turn[i], rates[i], step);
        }
        for (side = 1; side < points; side++) {
            double on = reach * side;
            for (i = 0; i < n; i++) {
                w->ahead[i] = x[i] + on * way[i] + 0.5 * on * on * bend[i];
                if (w->ahead[i] < lower[i] || w->ahead[i] > upper[i]) return 0;
            }
            for (i = 0; i < m; i++) {
                double shown = number % 2 ? -w->shown[i] : w->shown[i];
                w->close[i] = rates[i] + (depth ? on * turn[i] + 0.5 * on * on * shown : on * shown);
            }
            if (!seen_at(b, D, F, w->ahead, t + on, w->close, goes + side * n, places + side * n, quantities + side * count))
                return 0;
        }
        for (i = 0; i < m; i++) w->size[i] = 0.0;
        for (i = 0; i < s; i++) {
            double here = i < n ? places[i] : quantities[chain[i - n]], goes_by = 0.0, bends_by = 0.0, faster = 0.0;
            for (side = 1; side < points; side++) {
                double change = (i < n ? places[side * n + i] : quantities[side * count + chain[i - n]]) - here;
                /* Whether a quantity shows anything across the looks. */
                if (i >= n && change != 0.0) w->size[i - n] = 1.0;
                goes_by += first[side] * change;
                if (depth) bends_by += seconds[side] * change;
                if (depth && i < fixed) faster += first[side] * (goes[side * n + i] - goes[i]);
            }
            if (i < n) {
                right[i] = (i < fixed ? goes[i] : 0.0) - goes_by / reach;
                bent[i] = faster / reach - bends_by / (reach * reach);
            } else {
                right[i] = goes_by / reach - rates[i - n];
                bent[i] = depth ? bends_by / (reach * reach) - turn[i - n] : 0.0;
            }
        }
        apply(w->inverse, s, s, s, right, by, 0);
        if (depth) {
            memcpy(right, bent, (size_t)s * sizeof(double));
            apply(w->inverse, s, s, s, right, bent, 0);
            apply(w->reads, m, s, m, bent + n, by, 1);
            memcpy(right, by, (size_t)s * sizeof(double));
            apply(w->both, s, s, s, right, by, 0);
        }
        memcpy(w->held, by + n, (size_t)m * sizeof(double));
        apply(w->follow[depth], m, s, m, w->held, by, 1);
        if (depth) {
            apply(w->bends, n, s, n, by, bent, 1);
            if (!all_finite(bent, s)) return 0;
            for (i = 0; i < n; i++) bend[i] += bent[i];
            for (i = 0; i < m; i++) turn[i] += bent[n + i];
        }
        if (!all_finite(by, s)) return 0;
        if (w->any_free) {
            apply(w->moves, m, n, m, by + n, off, 0);
            for (i = 0; i < n; i++) x[i] = fmin(fmax(x[i] + off[i], lower[i]), upper[i]);
        }
        for (i = 0; i < n; i++) way[i] += by[i];
        for (i = 0; i < m; i++) w->round[i] = ROUNDED_OF(quantities[chain[i]], w->rough[chain[i]]);
        for (i = 0; i < m; i++) {
            double size, source = fabs(quantities[chain[i]]);
            int steady = depth && fabs(bent[n + i]) <= SETTLED * fmax(fabs(turn[i]), fabs(rates[i]) / step);
            rates[i] += by[n + i];
            w->largest[i] = fmax(w->largest[i], fabs(rates[i]));
            size = fmax(fabs(rates[i]), BEFORE * w->largest[i]);
            if (steady) size = fmax(size, fabs(turn[i]) * step);
            {
                /* What rounding leaves of a rate is not only that of its own quantity: the rounding of the other
                   quantities is in it too, through how the rates follow from them; see ``Onward._solved``. */
                const double *row = w->inverse + (n + i) * s;
                int64_t j;
                carried = 0.0;
                for (j = 0; j < m; j++) carried += fabs(row[n + j]) * w->round[j];
                if (carried < w->round[i]) carried = w->round[i];
            }
            w->allowed[i] = close * size + carried / (FARTHEST * whole);
            if (depth) {
                /* Rounding of the second differences too, as far as that is nothing in a step. */
                double noise = 0.0, far = DEEP_AHEAD * whole;
                int64_t j;
                for (j = 0; j < m; j++) noise += w->noise[(n + i) * m + j] * w->round[j];
                w->allowed[i] += fmin(noise / (far * far), close * source / step);
            }
            if (w->round[i] / 16.0 / reach > close * size) {
                rounded = 1;
                /* A quantity that is rounded by more than its size says gives its rate only to a look far enough. */
                if (!depth && ahead < FARTHEST && ROUGHER * w->rough[chain[i]] > 16.0 * ROUNDED * source) done = 0;
            }
            if (carried / 16.0 / reach > close * size) rounded = 1;
            /* And one that the last step moved shows nothing at all across looks that are too near. */
            if (!depth && ahead < FARTHEST && w->begun[i] != 0.0 && w->size[i] == 0.0) { done = 0; rounded = 1; }
        }
        of_vectors(w, D, x, quantities, chain, depth, whole, step);
        for (i = 0; i < m; i++) if (!(fabs(by[n + i]) <= w->allowed[i])) done = 0;
        for (i = 0; i < n; i++) {
            double scale = fmax(fabs(way[i]), FLOOR * fabs(x[i]) / step);
            off[i] = fabs(by[i]);
            if (w->free[i] || off[i] <= close * scale + 16.0 * ROUNDED * fabs(x[i]) / reach) off[i] = 0.0;
            if (done && !(off[i] <= LOOSER * close * scale)) {
                /* As far as it goes with rates that are off by what they may be, and with rounding. */
                double lead = ROUNDED * fmax(fabs(x[i]), 1.0) / step, far = DEEP_AHEAD * whole;
                int64_t j;
                for (j = 0; j < m; j++) {
                    lead += fabs(w->inverse[i * s + n + j]) * w->allowed[j];
                    if (depth) lead += w->noise[i * m + j] * w->round[j] / (far * far);
                }
                if (!(off[i] <= LOOSER * close * scale + lead)) done = 0;
            }
        }
        for (i = 0; done && i < m; i++) {
            double sum = 0.0;
            int64_t j;
            for (j = 0; j < n; j++) sum += w->seen[i * n + j] * off[j];
            if (!(sum <= w->allowed[i])) done = 0;
        }
        if (done) {
            memcpy(w->way, way, (size_t)n * sizeof(double));
            memcpy(w->bend, bend, (size_t)n * sizeof(double));
            memcpy(w->turn, turn, (size_t)m * sizeof(double));
            w->turned = turned;
            return 1;
        }
        if (depth) ahead = DEEP_AHEAD * (number % 2 ? 1.0 : NEARER);
        else ahead = rounded ? fmin(FARTHER * ahead, FARTHEST) : NEARER * ahead;
    }
    return 0;
}

/* ``Onward.rates`` at the point of the buffers, which end as they were. */
static int whole_rates(Director *d, Whole *w, double **b, const int64_t *D, double *F, double t, double step,
                       double close, double *rates)
{
    const int64_t *unknowns = D + D[T_UNKNOWNS], *known = D + D[T_CHAIN_KNOWN];
    int64_t i;
    int fresh = !w->there, found = 0, depth;
    for (i = 0; i < w->n; i++) if (!isfinite(w->x[i] = b[VALUES][unknowns[i]])) return 0;
    for (i = 0; i < w->m; i++) if (!isfinite(w->begun[i] = b[VALUES][known[i]])) return 0;
    save(b, d, d->probed);
    context(b, D, -1.0, 1);
    while (1) {
        if (fresh) {
            w->there = whole_look(w, b, D, F, t, step, w->x, w->begun);
            if (!w->there) break;
        }
        for (depth = w->depth; depth < 2 && !found; depth++)
            if (whole_solved(w, b, D, F, t, step, close, depth, rates)) { found = 1; w->depth = depth; w->at = t; }
        if (found || fresh) break;
        fresh = 1;
    }
    restore(b, d, d->probed);
    return found;
}

/* ``Switching._onward``: the rates after the sample into the buffers, and the point made consistent with them. */
static int whole_onward(Director *d, double **b, const int64_t *D, double *F, double t, double step, double close, double rtol)
{
    const int64_t *unknowns = D + D[T_UNKNOWNS], *known = D + D[T_CHAIN_KNOWN];
    Whole *w = whole_of(d, D);
    double rates[RATES], found[RATES];
    int64_t i;
    int again, done = 0;
    if (!w || !(step > 0.0) || !isfinite(step)) return 0;
    for (again = 0; again < 4 && !done; again++) {
        if (!whole_rates(d, w, b, D, F, t, step, close, found)) return 0;
        if (again) {
            for (done = 1, i = 0; i < w->m; i++) if (!(fabs(found[i] - rates[i]) <= w->allowed[i])) done = 0;
            if (done) break;
        }
        memcpy(rates, found, (size_t)w->m * sizeof(double));
        for (i = 0; i < w->m; i++) b[VALUES][known[i]] = rates[i];
        for (i = 0; i < w->n; i++) b[VALUES][unknowns[i]] = w->point[i];
        if (!settle(d, b, D, F, t, d->references, rtol, 0)) return 0;
        for (i = 0; i < w->m; i++) b[VALUES][known[i]] = rates[i];
        for (i = 0; i < w->n; i++) w->off[i] = b[VALUES][unknowns[i]] - w->point[i];
        done = leaves(w, w->depth, w->off, w->point);
    }
    if (done) goes_on(d, D, t, w->way, w->bend);
    return done;
}
