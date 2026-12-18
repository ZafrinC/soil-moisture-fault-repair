#include <math.h>
#include "detector.h"
#include "params.h"

void det_init(det_state_t *s) {
  s->sp = s->sm = 0.0f; s->alpha_t = ACI_ALPHA; s->alpha_int = ACI_ALPHA; s->run_ex = 0; s->episode = 0;
}

/* (1 - alpha)(1 + 1/n) empirical quantile, read from the quantile table */
float aci_q(float alpha_t) {
  if (alpha_t <= 0.0f) return INFINITY;
  if (alpha_t >= 1.0f) return 0.0f;
  float lev = (1.0f - alpha_t) * (1.0f + 1.0f / (float)N_CAL);
  if (lev > 1.0f) lev = 1.0f;
  float pos = lev * (float)(N_QTAB - 1);
  int i = (int)ceilf(pos);
  if (i > N_QTAB - 1) i = N_QTAB - 1;
  return QTAB[i];
}

static float scale_at(int gap, int wet) {
  if (gap < 1) gap = 1;
  if (gap > GMAX) gap = GMAX;
  return wet ? SCALE_WET[gap] : SCALE_DRY[gap];
}

det_out_t det_step(det_state_t *s, float y, float yhat, float y_anchor, int gap, int wet, int plaus_alarm) {
  det_out_t o;
  float sc = scale_at(gap, wet);
  float q = aci_q(s->alpha_t);
  float qi = aci_q(s->alpha_int);
  int fin = isfinite(y) && y >= 0.0f && y <= 1.0f;
  float z = (fin && isfinite(yhat)) ? (y - yhat) / sc : NAN;
  int exceed = isfinite(z) && fabsf(z) > q;
  int c_alarm = 0;
  float cap = 2.0f * (isfinite(CUSUM_H_WET) && CUSUM_H_WET > CUSUM_H_DRY ? CUSUM_H_WET : CUSUM_H_DRY);
  if (isfinite(z)) {
    s->sp = fminf(fmaxf(0.0f, s->sp + z - CUSUM_K), cap);
    s->sm = fminf(fmaxf(0.0f, s->sm - z - CUSUM_K), cap);
    c_alarm = fmaxf(s->sp, s->sm) > (wet ? CUSUM_H_WET : CUSUM_H_DRY);
  }
  s->run_ex = exceed ? s->run_ex + 1 : 0;
  int x_alarm = (float)s->run_ex >= (wet ? ACI_M_WET : ACI_M_DRY);
  int r_alarm = plaus_alarm || !fin;
  int al = r_alarm || c_alarm || x_alarm;
  if (al && s->episode >= T_RESET && fin && !plaus_alarm) {   /* re-acquisition */
    al = 0; s->sp = s->sm = 0.0f; s->run_ex = 0;
  }
  s->episode = al ? s->episode + 1 : 0;
  if (!al && fin && isfinite(z)) {
    s->alpha_t += ACI_GAMMA * (ACI_ALPHA - (float)exceed);
    s->alpha_int += ACI_GAMMA_INT * (ACI_ALPHA - (float)(fabsf(z) > qi));
  }
  o.alarm = al; o.yhat = yhat; o.halfw = qi * sc; o.z = z;
  o.action = 0;
  if (al) o.action = (isfinite(yhat) && o.halfw <= GATE_TAU_W && fabsf(yhat - y_anchor) <= GATE_TAU_D) ? 1 : 2;
  return o;
}
