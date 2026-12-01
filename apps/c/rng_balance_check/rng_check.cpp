// Checks that ops_fill_random_uniform on int dats splits 50/50 about 0 and covers the full
// [INT_MIN, INT_MAX] range, using oSEM's mapping and sign test. Same source for CPU and GPU builds.
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#define OPS_3D
#define OPS_API 2
#include "ops_seq.h"
#include "rng_check_kernels.h"

int ops_get_proc();
int ops_num_procs();

int main(int argc, char **argv)
{
  ops_init(argc, argv, 1);

  int nx = 64, ny = 64, nz = 64, nfill = 20;
  unsigned int seed = 42;
  double zlim = 5.0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "-ngrid") == 0 && i + 3 < argc) {
      nx = atoi(argv[i + 1]); ny = atoi(argv[i + 2]); nz = atoi(argv[i + 3]); i += 3;
    } else if (strcmp(argv[i], "-nfill") == 0 && i + 1 < argc) {
      nfill = atoi(argv[++i]);
    } else if (strcmp(argv[i], "-seed") == 0 && i + 1 < argc) {
      seed = (unsigned int)strtoul(argv[++i], NULL, 10);
    } else if (strcmp(argv[i], "-zlim") == 0 && i + 1 < argc) {
      zlim = atof(argv[++i]);
    }
  }
  // Per-fill counts are int reductions; 6 components land in one histogram.
  if (6.0 * nx * ny * nz >= 2147483647.0) {
    ops_printf("ERROR: 6*nx*ny*nz must be < 2^31 (int reduction counts)\n");
    ops_exit();
    return 1;
  }

  ops_block block = ops_decl_block(3, "block");
  int size[3] = {nx, ny, nz};
  int base[3] = {0, 0, 0};
  int d_m[3] = {0, 0, 0};
  int d_p[3] = {0, 0, 0};
  int *value = NULL;
  ops_dat x_rng = ops_decl_dat(block, 1, size, base, d_m, d_p, value, "int", "x_rng");
  ops_dat bulk_rng = ops_decl_dat(block, 5, size, base, d_m, d_p, value, "int", "bulk_rng");

  int s3D_000[] = {0, 0, 0};
  ops_stencil S000 = ops_decl_stencil(3, 1, s3D_000, "000");

  ops_reduction h_neg = ops_decl_reduction_handle(6 * sizeof(int), "int", "neg");
  ops_reduction h_odd = ops_decl_reduction_handle(6 * sizeof(int), "int", "odd");
  ops_reduction h_hist = ops_decl_reduction_handle(10 * sizeof(int), "int", "hist");
  ops_reduction h_usum = ops_decl_reduction_handle(6 * sizeof(double), "double", "usum");
  ops_reduction h_min = ops_decl_reduction_handle(sizeof(int), "int", "rmin");
  ops_reduction h_max = ops_decl_reduction_handle(sizeof(int), "int", "rmax");
  ops_reduction h_zero = ops_decl_reduction_handle(sizeof(int), "int", "nzero");

  ops_partition("");

  // One init, then repeated fills, as oSEM does for eddy_bulk_rng.
  ops_randomgen_init(seed, 0);

  long long neg[6] = {0}, odd[6] = {0}, hist[10] = {0}, nzero = 0;
  double usum[6] = {0};
  int gmin = 2147483647, gmax = -2147483647 - 1;
  int range[6] = {0, nx, 0, ny, 0, nz};

  for (int f = 0; f < nfill; f++) {
    ops_fill_random_uniform(x_rng);
    ops_fill_random_uniform(bulk_rng);
    ops_par_loop(rng_stats, "rng_stats", block, 3, range,
                 ops_arg_dat(x_rng, 1, S000, "int", OPS_READ),
                 ops_arg_dat(bulk_rng, 5, S000, "int", OPS_READ),
                 ops_arg_reduce(h_neg, 6, "int", OPS_INC),
                 ops_arg_reduce(h_odd, 6, "int", OPS_INC),
                 ops_arg_reduce(h_hist, 10, "int", OPS_INC),
                 ops_arg_reduce(h_usum, 6, "double", OPS_INC),
                 ops_arg_reduce(h_min, 1, "int", OPS_MIN),
                 ops_arg_reduce(h_max, 1, "int", OPS_MAX),
                 ops_arg_reduce(h_zero, 1, "int", OPS_INC));
    int r_neg[6], r_odd[6], r_hist[10], r_min, r_max, r_zero;
    double r_usum[6];
    ops_reduction_result(h_neg, r_neg);
    ops_reduction_result(h_odd, r_odd);
    ops_reduction_result(h_hist, r_hist);
    ops_reduction_result(h_usum, r_usum);
    ops_reduction_result(h_min, &r_min);
    ops_reduction_result(h_max, &r_max);
    ops_reduction_result(h_zero, &r_zero);
    for (int c = 0; c < 6; c++) { neg[c] += r_neg[c]; odd[c] += r_odd[c]; usum[c] += r_usum[c]; }
    for (int b = 0; b < 10; b++) hist[b] += r_hist[b];
    nzero += r_zero;
    if (r_min < gmin) gmin = r_min;
    if (r_max > gmax) gmax = r_max;
  }

  // Statistics over N draws per component; z-scores against the ideal uniform 32-bit source.
  double N = (double)nx * ny * nz * nfill;
  const char *names[6] = {"x_rng", "bulk_rng[0]", "bulk_rng[1]", "bulk_rng[2]", "bulk_rng[3]", "bulk_rng[4]"};
  int pass = 1;

  ops_printf("\nrng_balance_check: %s, %d ranks, grid %dx%dx%d, %d fills, seed %u\n",
             argv[0], ops_num_procs(), nx, ny, nz, nfill, seed);
  ops_printf("draws per component N = %.0f, |z| limit %.1f\n\n", N, zlim);
  ops_printf("%-12s %10s %8s %10s %8s %10s %8s\n", "component", "frac<0", "z", "frac_odd", "z", "mean_u", "z");
  for (int c = 0; c < 6; c++) {
    double fn = neg[c] / N, fo = odd[c] / N, mu = usum[c] / N;
    double zn = (neg[c] - 0.5 * N) / (0.5 * sqrt(N));
    double zo = (odd[c] - 0.5 * N) / (0.5 * sqrt(N));
    double zu = (mu - 0.5) / sqrt(1.0 / (12.0 * N));
    int ok = fabs(zn) < zlim && fabs(zo) < zlim && fabs(zu) < zlim;
    pass &= ok;
    ops_printf("%-12s %10.6f %8.2f %10.6f %8.2f %10.6f %8.2f %s\n", names[c], fn, zn, fo, zo, mu, zu, ok ? "" : "<-- FAIL");
  }

  // Chi-square of the 10-bin histogram of u over all 6 components (9 dof; 1e-5 tail at 39.3).
  double M = 6.0 * N, chi2 = 0.0;
  ops_printf("\nhistogram of u = (r + 2^31) / (2^32 - 1), all components:\n");
  for (int b = 0; b < 10; b++) {
    double e = M / 10.0, d = hist[b] - e;
    chi2 += d * d / e;
    ops_printf("  [%.1f,%.1f) %12lld  (%.6f)\n", 0.1 * b, 0.1 * (b + 1), hist[b], hist[b] / M);
  }
  int chi_ok = chi2 < 39.3;
  pass &= chi_ok;
  ops_printf("chi2 = %.2f (9 dof, limit 39.3) %s\n", chi2, chi_ok ? "" : "<-- FAIL");

  // Range: with M draws, the extremes should sit within ~2^32/M of INT_MIN and INT_MAX.
  double umin = (gmin + 2147483648.0) / 4294967295.0, umax = (gmax + 2147483648.0) / 4294967295.0;
  double tol = 50.0 / M;
  int range_ok = umin < tol && umax > 1.0 - tol;
  pass &= range_ok;
  ops_printf("\nraw min %d, raw max %d  ->  u in [%.3e, 1 - %.3e] (limit %.1e) %s\n",
             gmin, gmax, umin, 1.0 - umax, tol, range_ok ? "" : "<-- FAIL");
  ops_printf("exact zeros: %lld of %.0f draws\n", nzero, M);

  ops_printf("\nRESULT,%d,%d,%d,%d,%d,%u,%.6f,%.6f,%.2f,%d,%d,%s\n", ops_num_procs(), nx, ny, nz, nfill, seed,
             (double)(neg[0] + neg[1] + neg[2] + neg[3] + neg[4] + neg[5]) / M,
             (usum[0] + usum[1] + usum[2] + usum[3] + usum[4] + usum[5]) / M, chi2, gmin, gmax, pass ? "PASS" : "FAIL");

  ops_exit();
  return pass ? 0 : 1;
}
