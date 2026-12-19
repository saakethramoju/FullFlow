/* The classic run of examples/transient/33predator_prey.py, written by hand.

   Same equations, same method (backward Euler), same steps (dt = 0.01 to 60 years),
   same tolerance and the same Newton rules as FullFlow's step loop: residual rows
   scaled as FullFlow scales them, a Jacobian by forward differences, kept across
   steps with Broyden updates, rebuilt when convergence slows. Tracked values are
   stored for every step, as the example keeps them.

   cc -O2 -o predator_prey predator_prey.c -lm && ./predator_prey
*/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define N 2
static const double A = 1.0, B = 0.5, C = 0.8, D = 0.01;

static void rates(const double *x, double *f) {
    f[0] = x[0] * (A - B * x[1]);
    f[1] = x[1] * (-C + D * x[0]);
}

/* Rows of one step: ((x - previous - dt * rate) / scale) / dt, as FullFlow writes them. */
static void residual(const double *x, const double *previous, double dt, double *r) {
    double f[N];
    rates(x, f);
    for (int i = 0; i < N; i++) {
        double flux = dt * f[i];
        double scale = fmax(fmax(fabs(x[i]), fabs(previous[i])), fmax(fabs(flux), 1.0));
        r[i] = ((x[i] - previous[i] - flux) / scale) / dt;
    }
}

static int solve2(const double m[N][N], const double *rhs, double *out) {
    double det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if (det == 0.0 || !isfinite(det)) return 0;
    out[0] = (rhs[0] * m[1][1] - m[0][1] * rhs[1]) / det;
    out[1] = (m[0][0] * rhs[1] - rhs[0] * m[1][0]) / det;
    return 1;
}

int main(void) {
    const double dt = 0.01, t_final = 60.0, rtol = 1e-8;
    const int steps = (int)llround(t_final / dt);
    const double step = cbrt(2.220446049250313e-16);
    double *track = malloc(sizeof(double) * 4 * (steps + 1));
    double best = 1e30, final_hares = 0.0, final_lynx = 0.0;
    long evaluations = 0, builds = 0;
    for (int repeat = 0; repeat < 20; repeat++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        double x[N] = {40.0, 1.0}, previous[N], older[N] = {0.0, 0.0};
        double jac[N][N], scale_row[N] = {1.0, 1.0}, scale_col[N];
        int have = 0, history = 0;
        evaluations = builds = 0;
        track[0] = 0.0; track[1] = x[0]; track[2] = x[1]; track[3] = 0.0;
        for (int n = 1; n <= steps; n++) {
            double r[N], scaled[N], dx[N], trial[N], r_trial[N];
            for (int i = 0; i < N; i++) previous[i] = x[i];
            /* Start from a straight line through the last two points. */
            if (history) for (int i = 0; i < N; i++) x[i] = previous[i] + (previous[i] - older[i]);
            residual(x, previous, dt, r); evaluations++;
            double norm = 0.0;
            int converged = 0;
            for (int iteration = 0; iteration <= 12 && !converged; iteration++) {
                if (!have) {
                    for (int j = 0; j < N; j++) {
                        double h = step * fmax(fabs(x[j]), 1.0), keep = x[j];
                        x[j] = keep + h;
                        residual(x, previous, dt, r_trial); evaluations++;
                        for (int i = 0; i < N; i++) jac[i][j] = (r_trial[i] - r[i]) / (x[j] - keep);
                        x[j] = keep;
                    }
                    for (int j = 0; j < N; j++) scale_col[j] = fmax(fabs(x[j]), 1.0);
                    for (int i = 0; i < N; i++) {
                        double size = 0.0;
                        for (int j = 0; j < N; j++) size = fmax(size, fabs(jac[i][j] * scale_col[j]));
                        scale_row[i] = fmin(fmax(size, 1e-10), 1e12);
                    }
                    for (int i = 0; i < N; i++)
                        for (int j = 0; j < N; j++) jac[i][j] = jac[i][j] * scale_col[j] / scale_row[i];
                    have = 1; builds++;
                }
                norm = 0.0;
                for (int i = 0; i < N; i++) { scaled[i] = r[i] / scale_row[i]; norm = fmax(norm, fabs(scaled[i])); }
                if (norm <= rtol) { converged = 1; break; }
                double minus[N] = {-scaled[0], -scaled[1]};
                if (!solve2(jac, minus, dx)) { have = 0; continue; }
                for (int j = 0; j < N; j++) trial[j] = x[j] + dx[j] * scale_col[j];
                residual(trial, previous, dt, r_trial); evaluations++;
                double trial_norm = 0.0, change[N];
                for (int i = 0; i < N; i++) {
                    double value = r_trial[i] / scale_row[i];
                    change[i] = value - scaled[i];
                    trial_norm = fmax(trial_norm, fabs(value));
                }
                if (!(trial_norm < norm) && trial_norm > rtol) { have = 0; continue; }
                /* Broyden's update of the scaled matrix. */
                double ss = dx[0] * dx[0] + dx[1] * dx[1];
                if (ss > 0.0)
                    for (int i = 0; i < N; i++) {
                        double product = jac[i][0] * dx[0] + jac[i][1] * dx[1];
                        for (int j = 0; j < N; j++) jac[i][j] += (change[i] - product) * dx[j] / ss;
                    }
                for (int j = 0; j < N; j++) x[j] = trial[j];
                for (int i = 0; i < N; i++) r[i] = r_trial[i];
                if (trial_norm <= rtol) converged = 1;
            }
            if (!converged) { fprintf(stderr, "step %d did not converge\n", n); return 1; }
            for (int i = 0; i < N; i++) older[i] = previous[i];
            history = 1;
            double f[N];
            rates(x, f);
            track[4 * n] = n * dt; track[4 * n + 1] = x[0]; track[4 * n + 2] = x[1]; track[4 * n + 3] = f[0];
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double elapsed = (t1.tv_sec - t0.tv_sec) + 1e-9 * (t1.tv_nsec - t0.tv_nsec);
        if (elapsed < best) best = elapsed;
        final_hares = x[0]; final_lynx = x[1];
    }
    printf("steps %d, evaluations %ld, matrices %ld, best of 20: %.6f ms\n", steps, evaluations, builds, best * 1e3);
    printf("final hares %.12g, lynx %.12g\n", final_hares, final_lynx);
    free(track);
    return 0;
}
