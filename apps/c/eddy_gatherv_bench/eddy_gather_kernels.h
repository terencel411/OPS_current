#ifndef EDDY_GATHER_KERNELS_H
#define EDDY_GATHER_KERNELS_H

// Deterministic eddy state from the global index, so every gather can be checked exactly.
void init_eddies(ACC<double>& eddy_x, ACC<double>& eddy_y, ACC<double>& eddy_z, ACC<double>& eddy_r,
                 ACC<int>& eddy_eps_x, ACC<int>& eddy_eps_y, ACC<int>& eddy_eps_z, const int* idx){
  int g = idx[0] + ebox_x * (idx[1] + ebox_y * idx[2]);
  eddy_x(0,0,0) = (g % 1000) * 0.1;
  eddy_y(0,0,0) = g * 0.5;
  eddy_z(0,0,0) = -1.0 * g;
  eddy_r(0,0,0) = 1.0 + (g % 7);
  eddy_eps_x(0,0,0) = (g % 2 == 0) ? 1 : -1;
  eddy_eps_y(0,0,0) = (g % 3 == 0) ? 1 : -1;
  eddy_eps_z(0,0,0) = (g % 5 < 2) ? 1 : -1;
}

// All 7 dats OPS_RW, as oSEM's convect_eddies writes all 7: each one is dirty on the device.
void convect_eddies(ACC<double>& eddy_x, ACC<double>& eddy_y, ACC<double>& eddy_z, ACC<double>& eddy_r,
                    ACC<int>& eddy_eps_x, ACC<int>& eddy_eps_y, ACC<int>& eddy_eps_z){
  eddy_x(0,0,0) = eddy_x(0,0,0) + eddy_dt;
  eddy_r(0,0,0) = eddy_r(0,0,0);
  if (eddy_x(0,0,0) > eddy_lx) {
    eddy_x(0,0,0) = eddy_x(0,0,0) - eddy_lx;
    eddy_y(0,0,0) = eddy_y(0,0,0) + 1.0;
    eddy_z(0,0,0) = eddy_z(0,0,0) - 1.0;
    eddy_eps_x(0,0,0) = -eddy_eps_x(0,0,0);
    eddy_eps_y(0,0,0) = -eddy_eps_y(0,0,0);
    eddy_eps_z(0,0,0) = -eddy_eps_z(0,0,0);
  }
}

// Inflow-plane consumer, like oSEM's Kernel030: takes the gathered arrays as ops_arg_gbl
// but reads one eddy per point, so its time is the gbl upload, not the eddy sum.
void consume_eddies(ACC<double>& u, const double* ex, const double* ey, const double* ez, const double* er,
                    const int* sx, const int* sy, const int* sz, const int* idx){
  int g = (idx[1] * grid_nz + idx[2]) % neddies;
  u(0,0,0) = ex[g] + ey[g] + ez[g] + er[g] + sx[g] + sy[g] + sz[g];
}

#endif
