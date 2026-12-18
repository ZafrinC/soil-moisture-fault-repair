/* Laptop (single core) harness for the m2cgen C model: same vectors as the ESP32. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>
#include "test_vectors.h"
double lgbm_edge_score(double *input);
static double lat[N_VEC];
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
int main(void) {
  LARGE_INTEGER f, t0, t1; QueryPerformanceFrequency(&f);
  SetThreadAffinityMask(GetCurrentThread(), 1);
  double x[N_FEAT], maxdiff = 0, sum = 0, sink = 0;
  for (int i = 0; i < N_VEC; i++) {
    for (int j = 0; j < N_FEAT; j++) x[j] = (double)VEC_X[i * N_FEAT + j];
    QueryPerformanceCounter(&t0);
    double d = lgbm_edge_score(x);
    QueryPerformanceCounter(&t1);
    lat[i] = (double)(t1.QuadPart - t0.QuadPart) * 1e6 / (double)f.QuadPart;
    sum += lat[i]; sink += d;
    double df = fabs(d - (double)VEC_PY_DELTA[i]); if (df > maxdiff) maxdiff = df;
  }
  qsort(lat, N_VEC, sizeof(double), cmpd);
  printf("{\"n\": %d, \"c_latency_us_mean\": %.4f, \"c_latency_us_p95\": %.4f, \"c_max_abs_diff_vs_python\": %.3e, \"c_pass_1e-5\": %s}\n",
         N_VEC, sum / N_VEC, lat[(int)(0.95 * N_VEC)], maxdiff, maxdiff <= 1e-5 ? "true" : "false");
  return sink == 12345.678 ? 1 : 0;
}
