// Scaling test of ops_dat_global_fetch_data with oSEM's 7 eddy dats at a chosen eddy count.
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <algorithm>

#define OPS_3D
#define OPS_API 2
#include "ops_seq.h"
#ifdef OPS_MPI
#include <mpi.h>
#endif

// Constants visible to the kernels.
double eddy_lx;
double eddy_dt;
int neddies;
int grid_nz;
int ebox_x;
int ebox_y;

#include "eddy_gather_kernels.h"

#if defined(__has_include)
#  if __has_include(<nvtx3/nvToolsExt.h>)
#    include <nvtx3/nvToolsExt.h>
#    define EG_NVTX 1
#  endif
#endif
#ifndef EG_NVTX
#  define nvtxRangePushA(name) ((void)0)
#  define nvtxRangePop()       ((void)0)
#endif

int ops_get_proc();
int ops_num_procs();

// Wall time after all queued OPS work has finished on the device.
static double synced_time() {
  ops_execute();
  ops_device_sync(OPS_instance::getOPSInstance());
  double c, t;
  ops_timers_core(&c, &t);
  return t;
}

static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Max over ranks; the slowest rank sets the step time.
static double rank_max(double v) {
#ifdef OPS_MPI
  double r;
  MPI_Allreduce(&v, &r, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return r;
#else
  return v;
#endif
}

static long rank_sum(long v) {
#ifdef OPS_MPI
  long r;
  MPI_Allreduce(&v, &r, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  return r;
#else
  return v;
#endif
}

int main(int argc, char **argv)
{
  ops_init(argc, argv, 1);

  int nx = 256, ny = 128, nz = 64;
  int niter = 20, warmup = 2, verify_every = 0, consume = 1;
  neddies = 100000;
  int ebox[3] = {0, 0, 0};
  const char *tag = "run";
  for (int a = 1; a < argc; a++) {
    if (!strcmp(argv[a], "-ngrid") && a + 3 < argc) { nx = atoi(argv[a + 1]); ny = atoi(argv[a + 2]); nz = atoi(argv[a + 3]); }
    if (!strcmp(argv[a], "-neddies") && a + 1 < argc) neddies = atoi(argv[a + 1]);
    if (!strcmp(argv[a], "-ebox") && a + 3 < argc) { ebox[0] = atoi(argv[a + 1]); ebox[1] = atoi(argv[a + 2]); ebox[2] = atoi(argv[a + 3]); }
    if (!strcmp(argv[a], "-niter") && a + 1 < argc) niter = atoi(argv[a + 1]);
    if (!strcmp(argv[a], "-warmup") && a + 1 < argc) warmup = atoi(argv[a + 1]);
    if (!strcmp(argv[a], "-verify_every") && a + 1 < argc) verify_every = atoi(argv[a + 1]);
    if (!strcmp(argv[a], "-noconsume")) consume = 0;
    if (!strcmp(argv[a], "-tag") && a + 1 < argc) tag = argv[a + 1];
  }
  // Eddy dat shape: oSEM's {neddies,1,1} unless -ebox gives a 3D box (row-major eddy index).
  if (ebox[0] <= 0) { ebox[0] = neddies; ebox[1] = 1; ebox[2] = 1; }
  neddies = ebox[0] * ebox[1] * ebox[2];
  ebox_x = ebox[0];
  ebox_y = ebox[1];
  grid_nz = nz;
  eddy_lx = 100.0;
  eddy_dt = 0.37;

  ops_decl_const("eddy_lx", 1, "double", &eddy_lx);
  ops_decl_const("eddy_dt", 1, "double", &eddy_dt);
  ops_decl_const("neddies", 1, "int", &neddies);
  ops_decl_const("grid_nz", 1, "int", &grid_nz);
  ops_decl_const("ebox_x", 1, "int", &ebox_x);
  ops_decl_const("ebox_y", 1, "int", &ebox_y);

  ops_block block = ops_decl_block(3, "block");

  // One grid dat, so the block has the solver's y/z extent and the decomposition is realistic.
  ops_dat u;
  {
    int size[] = {nx, ny, nz}, base[] = {0, 0, 0};
    int halo_m[] = {-1, -1, -1}, halo_p[] = {1, 1, 1};
    double *value = NULL;
    u = ops_decl_dat(block, 1, size, base, halo_m, halo_p, value, "double", "u");
  }

  // Eddy dats as in oSEM_3d_ops_gatherv (1-deep halo along each non-unit axis).
  ops_dat ed[7];
  {
    const char *names[7] = {"eddy_x", "eddy_y", "eddy_z", "eddy_r", "eddy_eps_x", "eddy_eps_y", "eddy_eps_z"};
    int size[] = {ebox[0], ebox[1], ebox[2]}, base[] = {0, 0, 0};
    int halo_m[3], halo_p[3];
    for (int d = 0; d < 3; d++) { halo_m[d] = ebox[d] > 1 ? -1 : 0; halo_p[d] = -halo_m[d]; }
    for (int i = 0; i < 4; i++) {
      double *value = NULL;
      ed[i] = ops_decl_dat(block, 1, size, base, halo_m, halo_p, value, "double", names[i]);
    }
    for (int i = 4; i < 7; i++) {
      int *value = NULL;
      ed[i] = ops_decl_dat(block, 1, size, base, halo_m, halo_p, value, "int", names[i]);
    }
  }

  int s3D_000[] = {0, 0, 0};
  ops_stencil S000 = ops_decl_stencil(3, 1, s3D_000, "000");

  ops_partition("");

  const size_t N = (size_t)neddies;
  std::vector<double> gx(N), gy(N), gz(N), gr(N);
  std::vector<int> sx(N), sy(N), sz(N);
  double *gx_p = gx.data(), *gy_p = gy.data(), *gz_p = gz.data(), *gr_p = gr.data();
  int *sx_p = sx.data(), *sy_p = sy.data(), *sz_p = sz.data();
  char *gbuf[7] = {(char*)gx_p, (char*)gy_p, (char*)gz_p, (char*)gr_p, (char*)sx_p, (char*)sy_p, (char*)sz_p};

  // Host replica, advanced with the same arithmetic as the kernels.
  std::vector<double> hx(N), hy(N), hz(N), hr(N);
  std::vector<int> hsx(N), hsy(N), hsz(N);
  for (size_t g = 0; g < N; g++) {
    hx[g] = (g % 1000) * 0.1; hy[g] = g * 0.5; hz[g] = -1.0 * (double)g; hr[g] = 1.0 + (g % 7);
    hsx[g] = (g % 2 == 0) ? 1 : -1; hsy[g] = (g % 3 == 0) ? 1 : -1; hsz[g] = (g % 5 < 2) ? 1 : -1;
  }

  int eddy_range[] = {0, ebox[0], 0, ebox[1], 0, ebox[2]};
  int plane_range[] = {0, 1, 0, ny, 0, nz};

  ops_par_loop(init_eddies, "init_eddies", block, 3, eddy_range,
               ops_arg_dat(ed[0], 1, S000, "double", OPS_WRITE),
               ops_arg_dat(ed[1], 1, S000, "double", OPS_WRITE),
               ops_arg_dat(ed[2], 1, S000, "double", OPS_WRITE),
               ops_arg_dat(ed[3], 1, S000, "double", OPS_WRITE),
               ops_arg_dat(ed[4], 1, S000, "int", OPS_WRITE),
               ops_arg_dat(ed[5], 1, S000, "int", OPS_WRITE),
               ops_arg_dat(ed[6], 1, S000, "int", OPS_WRITE),
               ops_arg_idx());

  const int rank = ops_get_proc(), nranks = ops_num_procs();
  const size_t bytes_per_gather = N * (4 * sizeof(double) + 3 * sizeof(int));
  ops_printf("eddy_gatherv_bench: tag=%s nranks=%d ngrid=%dx%dx%d ebox=%dx%dx%d neddies=%d (%.3f MB per 7-dat gather) niter=%d warmup=%d consume=%d\n",
             tag, nranks, nx, ny, nz, ebox[0], ebox[1], ebox[2], neddies, bytes_per_gather / 1e6, niter, warmup, consume);
  if (ebox[0] > nx || ebox[1] > ny || ebox[2] > nz)
    ops_printf("WARNING: eddy box exceeds the grid, so it sets the decomposition and ops_partition's halo buffers (see README)\n");

  std::vector<double> t_conv, t_gath, t_cons, t_dat[7];
  long bad_total = 0;
  int checks = 0;

  for (int it = 0; it < niter; it++) {
    double t0 = synced_time();

    nvtxRangePushA("convect");
    ops_par_loop(convect_eddies, "convect_eddies", block, 3, eddy_range,
                 ops_arg_dat(ed[0], 1, S000, "double", OPS_RW),
                 ops_arg_dat(ed[1], 1, S000, "double", OPS_RW),
                 ops_arg_dat(ed[2], 1, S000, "double", OPS_RW),
                 ops_arg_dat(ed[3], 1, S000, "double", OPS_RW),
                 ops_arg_dat(ed[4], 1, S000, "int", OPS_RW),
                 ops_arg_dat(ed[5], 1, S000, "int", OPS_RW),
                 ops_arg_dat(ed[6], 1, S000, "int", OPS_RW));
    double t1 = synced_time();
    nvtxRangePop();

    nvtxRangePushA("gather");
    double td[7], tp = t1;
    for (int i = 0; i < 7; i++) {
      ops_dat_global_fetch_data(ed[i], 0, gbuf[i]);
      double tn = synced_time();
      td[i] = tn - tp; tp = tn;
    }
    double t2 = tp;
    nvtxRangePop();

    nvtxRangePushA("consume");
    if (consume)
      ops_par_loop(consume_eddies, "consume_eddies", block, 3, plane_range,
                   ops_arg_dat(u, 1, S000, "double", OPS_WRITE),
                   ops_arg_gbl(gx_p, neddies, "double", OPS_READ),
                   ops_arg_gbl(gy_p, neddies, "double", OPS_READ),
                   ops_arg_gbl(gz_p, neddies, "double", OPS_READ),
                   ops_arg_gbl(gr_p, neddies, "double", OPS_READ),
                   ops_arg_gbl(sx_p, neddies, "int", OPS_READ),
                   ops_arg_gbl(sy_p, neddies, "int", OPS_READ),
                   ops_arg_gbl(sz_p, neddies, "int", OPS_READ),
                   ops_arg_idx());
    double t3 = synced_time();
    nvtxRangePop();

    // Advance the replica and compare (outside the timed regions).
    for (size_t g = 0; g < N; g++) {
      hx[g] = hx[g] + eddy_dt;
      if (hx[g] > eddy_lx) {
        hx[g] = hx[g] - eddy_lx; hy[g] += 1.0; hz[g] -= 1.0;
        hsx[g] = -hsx[g]; hsy[g] = -hsy[g]; hsz[g] = -hsz[g];
      }
    }
    bool check = (it == 0) || (it == niter - 1) || (verify_every > 0 && it % verify_every == 0);
    if (check) {
      long bad = 0;
      for (size_t g = 0; g < N; g++)
        bad += (gx[g] != hx[g]) + (gy[g] != hy[g]) + (gz[g] != hz[g]) + (gr[g] != hr[g]) +
               (sx[g] != hsx[g]) + (sy[g] != hsy[g]) + (sz[g] != hsz[g]);
      bad_total += bad;
      checks++;
    }

    if (it >= warmup) {
      t_conv.push_back(t1 - t0);
      t_gath.push_back(t2 - t1);
      t_cons.push_back(t3 - t2);
      for (int i = 0; i < 7; i++) t_dat[i].push_back(td[i]);
    }
  }

  long bad_all = rank_sum(bad_total);
  double m_conv = rank_max(median(t_conv)), m_gath = rank_max(median(t_gath)), m_cons = rank_max(median(t_cons));
  double mn_gath = rank_max(t_gath.empty() ? 0.0 : *std::min_element(t_gath.begin(), t_gath.end()));
  double mx_gath = rank_max(t_gath.empty() ? 0.0 : *std::max_element(t_gath.begin(), t_gath.end()));
  double m_dat[7];
  for (int i = 0; i < 7; i++) m_dat[i] = rank_max(median(t_dat[i]));

  ops_printf("\nmedians over %d timed iterations, max over ranks (ms):\n", (int)t_gath.size());
  ops_printf("  convect             %10.4f\n", 1e3 * m_conv);
  ops_printf("  gather (7 fetches)  %10.4f   min %.4f  max %.4f   %.1f MB/s received per rank\n",
             1e3 * m_gath, 1e3 * mn_gath, 1e3 * mx_gath, m_gath > 0 ? bytes_per_gather / m_gath / 1e6 : 0.0);
  const char *dn[7] = {"eddy_x", "eddy_y", "eddy_z", "eddy_r", "eddy_eps_x", "eddy_eps_y", "eddy_eps_z"};
  for (int i = 0; i < 7; i++) ops_printf("    %-16s  %10.4f\n", dn[i], 1e3 * m_dat[i]);
  ops_printf("  consume (gbl H2D)   %10.4f\n", 1e3 * m_cons);
  ops_printf("verify: %d checks per rank, %ld mismatched values over all ranks -> %s\n",
             checks, bad_all, bad_all == 0 ? "PASS" : "FAIL");
  ops_printf("RESULT,%s,%d,%d,%d,%d,%d,%d,%d,%d,%zu,%d,%.6e,%.6e,%.6e,%.6e,%.6e,%s\n",
             tag, nranks, nx, ny, nz, ebox[0], ebox[1], ebox[2], neddies, bytes_per_gather, (int)t_gath.size(),
             m_conv, m_gath, mn_gath, mx_gath, m_cons, bad_all == 0 ? "PASS" : "FAIL");
  (void)rank;

  ops_exit();
  return bad_all == 0 ? 0 : 1;
}
