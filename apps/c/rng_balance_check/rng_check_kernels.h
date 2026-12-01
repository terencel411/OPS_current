#ifndef RNG_CHECK_KERNELS_H
#define RNG_CHECK_KERNELS_H

// Per-component sign/parity counts, [0,1] histogram and mean (oSEM's mapping), and raw min/max.
// Component 0 is x_rng (dim 1); 1-5 are bulk_rng (dim 5), as eddy_x_rng / eddy_bulk_rng in oSEM.
void rng_stats(const ACC<int>& x_rng, const ACC<int>& bulk_rng,
               int* neg, int* odd, int* hist, double* usum, int* rmin, int* rmax, int* nzero){
  int r[6];
  r[0] = x_rng(0,0,0);
  r[1] = bulk_rng(0,0,0,0);
  r[2] = bulk_rng(1,0,0,0);
  r[3] = bulk_rng(2,0,0,0);
  r[4] = bulk_rng(3,0,0,0);
  r[5] = bulk_rng(4,0,0,0);
  for (int c = 0; c < 6; c++) {
    if (r[c] < 0) neg[c] += 1;
    if (r[c] & 1) odd[c] += 1;
    if (r[c] == 0) nzero[0] += 1;
    double u = (r[c] + 2147483648.0) / (4294967295.0);
    usum[c] += u;
    int b = (int)(u * 10.0);
    if (b > 9) b = 9;
    if (b < 0) b = 0;
    hist[b] += 1;
    if (r[c] < rmin[0]) rmin[0] = r[c];
    if (r[c] > rmax[0]) rmax[0] = r[c];
  }
}

#endif
