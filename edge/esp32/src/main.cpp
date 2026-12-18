/* E11 benchmark: 1000 stored feature vectors -> lgbm_edge latency, Python agreement, heap, and
   the CUSUM + ACI + gate step on the same stream. Results are printed on Serial (115200). */
#include <Arduino.h>
#include <math.h>
#include "detector.h"
#include "params.h"
#include "test_vectors.h"

extern "C" double lgbm_edge_score(double *input);

static uint32_t lat[N_VEC];
static double xin[N_FEAT];

static int cmp_u32(const void *a, const void *b) {
  uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
  return (x > y) - (x < y);
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  uint32_t heap0 = ESP.getFreeHeap();
  double maxdiff = 0.0;
  det_state_t st;
  det_init(&st);
  int alarms = 0, repairs = 0, abstains = 0;
  uint32_t det_us = 0;
  for (int i = 0; i < N_VEC; i++) {
    for (int j = 0; j < N_FEAT; j++) xin[j] = (double)VEC_X[i * N_FEAT + j];
    uint32_t t0 = micros();
    double d = lgbm_edge_score(xin);
    lat[i] = micros() - t0;
    double diff = fabs(d - (double)VEC_PY_DELTA[i]);
    if (diff > maxdiff) maxdiff = diff;
    float yhat = VEC_ANCHOR[i] + (float)d;
    uint32_t t1 = micros();
    det_out_t o = det_step(&st, VEC_Y[i], yhat, VEC_ANCHOR[i], VEC_GAP[i], VEC_WET[i], 0);
    det_us += micros() - t1;
    alarms += o.alarm; repairs += (o.action == 1); abstains += (o.action == 2);
  }
  uint32_t heap1 = ESP.getFreeHeap();
  uint64_t sum = 0;
  for (int i = 0; i < N_VEC; i++) sum += lat[i];
  qsort(lat, N_VEC, sizeof(uint32_t), cmp_u32);
  Serial.printf("E11 n=%d\n", N_VEC);
  Serial.printf("latency_us mean=%.2f p95=%u max=%u\n", (double)sum / N_VEC, lat[(int)(0.95 * N_VEC)], lat[N_VEC - 1]);
  Serial.printf("detector_step_us mean=%.2f\n", (double)det_us / N_VEC);
  Serial.printf("max_abs_diff_vs_python=%.3e pass_1e-5=%d\n", maxdiff, maxdiff <= 1e-5);
  Serial.printf("free_heap_before=%u after=%u\n", heap0, heap1);
  Serial.printf("alarms=%d repairs=%d abstains=%d\n", alarms, repairs, abstains);
  Serial.printf("cpu_mhz=%u\n", getCpuFrequencyMhz());
}

void loop() { delay(10000); }
