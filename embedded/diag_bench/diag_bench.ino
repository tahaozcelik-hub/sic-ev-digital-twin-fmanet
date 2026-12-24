// Timing benchmark of the diagnosis chain on a microcontroller (written for the ESP32-H2; plain Arduino API).
// For every stored test window (blind-set scenarios, one per class) the sketch
//   1) checks the outputs of each stage against the reference values of the Python pipeline (CHK lines),
//   2) measures the execution time of each stage (TIME lines).
// Serial commands: 'r' = full run, 'q' = run without the float32 network (which takes most of the time).
#include <Arduino.h>
#include <math.h>
#include "esp_timer.h"
#include "diag.h"
#include "diag_params.h"
#include "diag_tests.h"

static float feat[DIAG_NFEAT], feat_s[DIAG_NFEAT], obs[4 * DIAG_NSLOW], op2[2], logits[4], proba[4];
static volatile int sink;

static void report(int t, const char *stage, int reps, int64_t total, int64_t best) {
  Serial.printf("TIME test=%d stage=%s reps=%d us_mean=%.1f us_min=%lld\n", t, stage, reps, (double)total / reps, (long long)best);
  Serial.flush();
}

#define TIME_IT(t, name, reps, call)                                   \
  do {                                                                 \
    int64_t total = 0, best = INT64_MAX;                               \
    for (int r_ = 0; r_ < (reps); r_++) {                              \
      int64_t t0_ = esp_timer_get_time();                              \
      call;                                                            \
      int64_t dt_ = esp_timer_get_time() - t0_;                        \
      total += dt_;                                                    \
      if (dt_ < best) best = dt_;                                      \
    }                                                                  \
    report(t, name, reps, total, best);                                \
    delay(2);                                                          \
  } while (0)

static void run_all(bool with_float) {
  Serial.printf("INFO cpu_mhz=%u nfeat=%d nfast=%d nslow=%d tests=%d free_heap=%u build=%s\n", (unsigned)getCpuFrequencyMhz(), DIAG_NFEAT, DIAG_NFAST,
                DIAG_NSLOW, N_TESTS, (unsigned)ESP.getFreeHeap(), __DATE__ " " __TIME__);
  for (int t = 0; t < N_TESTS; t++) {
    const diag_test_t *T = &TESTS[t];
    // ---- correctness against the Python reference
    diag_features(&T->w, feat, obs);
    diag_scale(feat, feat_s, op2);
    float e_raw = 0, e_s = 0; int worst = 0;
    for (int k = 0; k < DIAG_NFEAT; k++) {
      float er = fabsf(feat[k] - T->ref_feat[k]) / (fabsf(T->ref_feat[k]) + 1e-2f), es = fabsf(feat_s[k] - T->ref_feats[k]);
      if (er > e_raw) e_raw = er;
      if (es > e_s) { e_s = es; worst = k; }
    }
    int flag = diag_vds_flag(&T->w), rule = diag_rules(feat_s), cx = diag_trees(feat_s, proba);
    float e_x = 0; for (int k = 0; k < 4; k++) e_x = fmaxf(e_x, fabsf(proba[k] - T->ref_xgb[k]));
    int cq = diag_fmanet(&T->w, obs, feat_s, op2, 1, logits);
    float e_q = 0; for (int k = 0; k < 4; k++) e_q = fmaxf(e_q, fabsf(logits[k] - T->ref_logitq[k]));
    Serial.printf("CHK test=%d scen=%d label=%d feat_rel=%.3g feat_scaled=%.3g worst=%d(%.6g/%.6g) vds_flag=%d rule=%d/%d xgb=%d err=%.3g fixed=%d err=%.3g\n", t,
                  T->scenario, T->label, e_raw, e_s, worst, feat[worst], T->ref_feat[worst], flag, rule, T->ref_rule, cx, e_x, cq, e_q);
    Serial.flush(); delay(2);
    // ---- timing
    TIME_IT(t, "vds_flag", 200, sink = diag_vds_flag(&T->w));
    TIME_IT(t, "features", 20, diag_features(&T->w, feat, obs));
    TIME_IT(t, "scale", 100, diag_scale(feat, feat_s, op2));
    TIME_IT(t, "rules", 500, sink = diag_rules(feat_s));
    TIME_IT(t, "trees", 50, sink = diag_trees(feat_s, proba));
    TIME_IT(t, "fmanet_fixed", 3, sink = diag_fmanet(&T->w, obs, feat_s, op2, 1, logits));
    if (with_float) {
      int64_t t0 = esp_timer_get_time();
      int cf = diag_fmanet(&T->w, obs, feat_s, op2, 0, logits);
      int64_t dt = esp_timer_get_time() - t0;
      float e_f = 0; for (int k = 0; k < 4; k++) e_f = fmaxf(e_f, fabsf(logits[k] - T->ref_logit[k]));
      report(t, "fmanet_float", 1, dt, dt);
      Serial.printf("CHK test=%d float=%d err=%.3g\n", t, cf, e_f);
      Serial.flush(); delay(2);
    }
  }
  Serial.println("DONE");
  Serial.flush();
}

void setup() {
  Serial.begin(115200);
  delay(1000);
#if defined(ESP32)
  disableCore0WDT();
#endif
}

void loop() {
  if (Serial.available()) {
    int c = Serial.read();
    while (Serial.available()) Serial.read();
    if (c == 'r') run_all(true);
    else if (c == 'q') run_all(false);
  }
  delay(20);
}
