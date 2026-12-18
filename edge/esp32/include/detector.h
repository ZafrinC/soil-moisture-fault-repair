/* CUSUM + ACI + repair gate, plain C, same equations as detectors/hybrid.py and policy/gate.py. */
#pragma once
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  float sp, sm;        /* CUSUM statistics */
  float alpha_t;       /* ACI level (detector) */
  float alpha_int;     /* ACI level (repair intervals) */
  int run_ex;          /* consecutive exceedances */
  int episode;         /* current alarm episode length */
} det_state_t;

typedef struct {
  int alarm;           /* 1 = alarm */
  int action;          /* 0 keep, 1 repair, 2 abstain */
  float yhat, halfw, z;
} det_out_t;

void det_init(det_state_t *s);
float aci_q(float alpha_t);
/* y: observed SM5 (NAN if missing); yhat: model value from the anchor; y_anchor: LOCF value;
   gap: hours since anchor; wet: rain in last 6 h; plaus_alarm: Flagit-like/cross-depth flag. */
det_out_t det_step(det_state_t *s, float y, float yhat, float y_anchor, int gap, int wet, int plaus_alarm);

#ifdef __cplusplus
}
#endif
