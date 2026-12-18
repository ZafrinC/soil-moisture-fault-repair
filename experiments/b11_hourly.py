"""B11 part A (evaluation only, frozen r2, nothing tuned): hourly record of the frozen pipeline under test faults.

Usage: python -m experiments.b11_hourly --set heldout|fresh

Re-creates exactly the E4 (held-out) and B10 (fresh) fault cases: same test windows, test seeds
{101, 202, 303, 404, 505}, test fault family and placement indices. For every scored hour it stores truth,
observation, label, the anchored prediction, the ACI repair half-width (gamma_int 0.001), the LOCF value,
hybrid alarms and components, and the output/status of every policy, so that A1 (interval coverage by
subset), A2 (RMSE conventions, risk-coverage sweep, gate variants) and A3 (matched-FAR detection) are
computed offline by experiments/b11_analyze.py.
  heldout: hybrid-v2 pipeline + all E4 policies; A3 threshold sweeps:
           cusum_mask  bit j = standalone CUSUM alarm with threshold h * CUSUM_MULT[j]
           hyb_mask    bit j = hybrid-v2 alarm with residual CUSUM thresholds (h_dry, h_wet) * HYB_MULT[j]
                       (last bit: residual part off = Flagit-like rules + cross-depth only)
           if_score, ae_score: Isolation Forest / LSTM-AE anomaly scores (alarm = missing OR score > thr)
  fresh:   hybrid-v2 and hybrid-v3 pipelines (gated_v2, gated_v3) + the B10 policies.
Cached per station in results/b11_hourly_<set>/_parts_<frozen hash>/ (resumes after a stop).
"""
from __future__ import annotations

import argparse
import gc
import pickle
import time

import numpy as np
import pandas as pd

from experiments.b10_score import station_list, v3_flag
from experiments.common import Run, frozen_hash, require_frozen, runlog
from experiments.e4_faults import gate_params
from experiments.heldout import dev_stations, inject_sm5, load_station, segments
from experiments.memguard import MemoryPause, PeakSampler, free_gb, wait_for_ram
from experiments.pipeline import Context, Segment, _learned, hybrid_cfg, policies
from detectors.hybrid import HybridConfig, run_online

CUSUM_MULT = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
HYB_MULT = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0]      # + "off" as the last bit
POLICIES_HO = ["none", "always_locf", "always_rf", "always_lgbm", "risk_aware", "gated_lgbm_aci",
               "oracle_locf", "oracle_rf", "oracle_lgbm", "oracle_gated"]


def bits(masks: list[np.ndarray]) -> np.ndarray:
    out = np.zeros(len(masks[0]), np.int32)
    for j, m in enumerate(masks):
        out |= (m.astype(np.int32) << j)
    return out


def sweeps(seg, F):
    lo, hi, ctx = seg.lo, seg.hi, seg.ctx
    c = F["detectors"]["cusum"]
    cus = []
    for mlt in CUSUM_MULT:
        cfg = HybridConfig(use_rules=False, use_cross=False, use_aci=False, k=c["k"], h=c["h"] * mlt, t_reset=c["t_reset"])
        cus.append(run_online(seg.pred, seg.p1, lo, hi, ctx.scale, ctx.cal_scores, cfg, seg.rules, seg.cross,
                              seg.a0, seg.wet)["alarm"])
    h = F["detectors"]["hybrid"]
    hyb = []
    for mlt in HYB_MULT:
        cfg = hybrid_cfg(h, gamma_int=F["intervals"]["aci_gamma_int"])
        cfg.h, cfg.h_wet = cfg.h * mlt, (cfg.h_wet * mlt if cfg.h_wet is not None else None)
        hyb.append(run_online(seg.pred, seg.p1, lo, hi, ctx.scale, ctx.cal_scores, cfg, seg.flag, seg.cross,
                              seg.a0, seg.wet, seg.dz)["alarm"])
    cfg = hybrid_cfg(h, gamma_int=F["intervals"]["aci_gamma_int"], use_cusum=False, use_aci=False)
    hyb.append(run_online(seg.pred, seg.p1, lo, hi, ctx.scale, ctx.cal_scores, cfg, seg.flag, seg.cross,
                          seg.a0, seg.wet, seg.dz)["alarm"])
    j1 = HYB_MULT.index(1.0)
    assert np.array_equal(hyb[j1], seg.alarm), "hybrid sweep at x1 does not reproduce the frozen alarms"
    return bits(cus), bits(hyb)


def learned_scores(seg):
    from detectors.iforest import window_features
    from detectors.lstm_ae import SEQ, seq_features, windows
    lo, hi = seg.lo, seg.hi
    d = seg.ctx.learned
    s_if = d["iforest"].score(window_features(seg.y_raw, seg.sm10, seg.rain6))[lo:hi]
    X = seq_features(seg.y_raw, seg.sm10, seg.st.F["rain_1h"].to_numpy())
    ends = np.arange(max(lo, SEQ), hi)
    sc = np.zeros(len(seg.y_raw))
    sc[ends] = d["lstm_ae"].score(windows(X, ends))
    return s_if, sc[lo:hi]


def base_frame(st, spec, seg, lab, seed, tag):
    lo, hi = spec.lo, spec.hi
    comp = seg.o["components"]
    return pd.DataFrame({
        "wban": st.wban, "window": np.int8(spec.window), "seed": np.int16(seed), "i": np.arange(hi - lo, dtype=np.int16),
        "scored": spec.scored, "label": lab.astype("int8"), "truth": st.y[lo:hi].astype("float32"),
        "obs": seg.y[lo:hi].astype("float32"),
        f"yhat{tag}": seg.yhat.astype("float32"), f"halfw{tag}": seg.halfw.astype("float32"),
        f"locf{tag}": seg.locf.astype("float32"), f"gap{tag}": seg.gap.astype("int16"),
        f"alarm{tag}": seg.alarm, f"c_rules{tag}": comp[:, 0], f"c_cusum{tag}": comp[:, 1],
        f"c_cross{tag}": comp[:, 2], f"c_aci{tag}": comp[:, 3]})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["heldout", "fresh"])
    args = ap.parse_args()
    F = require_frozen()
    exp = f"b11_hourly_{args.set}"
    ho = args.set == "heldout"
    with Run(exp, f"python -m experiments.b11_hourly --set {args.set}") as run:
        t0 = time.time()
        ctx = Context(F, dev_stations(), with_cqr=False, with_learned_detectors=ho)
        gate, riskaware = gate_params(F)
        gint = F["intervals"]["aci_gamma_int"]
        parts = run.dir.parent / f"_parts_{frozen_hash()}"
        parts.mkdir(parents=True, exist_ok=True)
        SL = station_list("heldout_posthoc" if ho else "fresh")
        sampler = PeakSampler()
        for r in SL.itertuples():
            if (parts / f"{r.wban}.pkl").exists():
                print(f"{r.wban} cached", flush=True)
                continue
            try:
                waited = wait_for_ram(2.5, max_wait_s=float("inf"), log=lambda m: print(f"{r.wban}: {m}", flush=True))
            except MemoryPause as e:
                raise SystemExit(str(e))
            sampler.reset()
            ts = time.time()
            st = load_station(r.wban)
            frames, recs_all = [], []
            for spec in segments(st, "heldout"):
                for seed in F["data"]["seeds"]["fault_test"]:
                    df_obs, y5, lab, recs, types = inject_sm5(st, spec, seed, int(r.k))
                    fault = lab > 0
                    seg = Segment(ctx, st.wban, df_obs, y5, spec.lo, spec.hi, gamma_int=gint)
                    fr = base_frame(st, spec, seg, lab, seed, "")
                    P = policies(seg, gate, riskaware, fault=fault)
                    names = POLICIES_HO if ho else ["none", "always_locf", "risk_aware", "gated_lgbm_aci",
                                                    "oracle_lgbm", "oracle_gated"]
                    for k in names:
                        fr[f"out_{k}"] = P[k][0].astype("float32")
                        fr[f"st_{k}"] = P[k][1].astype("int8")
                    if ho:
                        fr["cusum_mask"], fr["hyb_mask"] = sweeps(seg, F)
                        s_if, s_ae = learned_scores(seg)
                        fr["if_score"], fr["ae_score"] = s_if.astype("float32"), s_ae.astype("float32")
                        fr["missing"] = ~np.isfinite(seg.y_raw[spec.lo:spec.hi])
                    else:
                        seg3 = Segment(ctx, st.wban, df_obs, y5, spec.lo, spec.hi, gamma_int=gint,
                                       flag_override=v3_flag(F, df_obs, y5))
                        f3 = base_frame(st, spec, seg3, lab, seed, "_v3")
                        for c in f3.columns:
                            if c.endswith("_v3"):
                                fr[c] = f3[c]
                        o3, s3 = policies(seg3, gate, riskaware, fault=None)["gated_lgbm_aci"]
                        fr["out_gated_v3"], fr["st_gated_v3"] = o3.astype("float32"), s3.astype("int8")
                    frames.append(fr)
                    recs_all += [{"window": spec.window, "seed": seed, "lo": spec.lo, **rc} for rc in recs]
            with open(parts / f"{r.wban}.pkl", "wb") as f:
                pickle.dump({"hourly": pd.concat(frames, ignore_index=True), "recs": recs_all, "types": types,
                             "thr": ({"if": {q: ctx.learned["iforest"].threshold(q) for q in (0.99,)},
                                      "ae": {q: ctx.learned["lstm_ae"].threshold(q) for q in (0.999,)}}
                                     if ho else None)}, f)
            st = frames = None
            gc.collect()
            pk, fr_ = sampler.peak_gb(), free_gb()
            runlog(f"{exp} station {r.wban}", time.time() - ts, "station done",
                   f"peak RSS {pk:.2f} GB; free RAM after {fr_:.2f} GB; paused {waited:.0f} s before start")
            print(f"{r.wban} done {time.time()-ts:.0f}s (total {time.time()-t0:.0f}s) peak {pk:.2f} GB", flush=True)
        run.note = f"{len(SL)} stations cached in {parts.name}; analysis in experiments.b11_analyze"
        (run.dir / "PARTS.txt").write_text(str(parts))


if __name__ == "__main__":
    main()
