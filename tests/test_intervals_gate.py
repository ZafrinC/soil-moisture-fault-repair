import numpy as np

from intervals.aci import ACI, split_q
from intervals.cqr import CQR
from intervals.local_recal import LocalRecal
from intervals.weighted_cp import WeightedCP
from policy import gate as G


def test_split_coverage_exchangeable():
    rng = np.random.default_rng(0)
    cal, test = np.abs(rng.normal(size=5000)), np.abs(rng.normal(size=20000))
    q = split_q(cal, 0.1)
    assert 0.88 <= (test <= q).mean() <= 0.92


def test_aci_restores_coverage_under_shift():
    rng = np.random.default_rng(1)
    cal = np.abs(rng.normal(size=5000))
    stream = np.abs(rng.normal(scale=2.0, size=20000))     # scale shift
    q0 = split_q(cal, 0.1)
    a = ACI(cal, 0.1, 0.01)
    cov = []
    for s in stream:
        q = a.q()
        cov.append(s <= q)
        a.update(s > q)
    assert (stream <= q0).mean() < 0.75
    assert abs(np.mean(cov[2000:]) - 0.9) < 0.02


def test_local_recal_uses_local_scores():
    rng = np.random.default_rng(2)
    loc = np.abs(rng.normal(scale=2.0, size=24 * 7))
    lr = LocalRecal(loc, 0.1)
    test = np.abs(rng.normal(scale=2.0, size=20000))
    assert 0.85 <= (test <= lr.q).mean() <= 0.95
    assert LocalRecal(np.array([]), 0.1).q == np.inf


def test_weighted_cp_beats_split_under_covariate_shift():
    rng = np.random.default_rng(3)
    xc = rng.normal(0, 1, (8000, 1))
    sc = np.abs(rng.normal(size=8000)) * (1 + 2 * (xc[:, 0] > 1))    # noisier for large x
    xt = rng.normal(1.5, 1, (8000, 1))
    st = np.abs(rng.normal(size=8000)) * (1 + 2 * (xt[:, 0] > 1))
    split = (st <= split_q(sc, 0.1)).mean()
    w = WeightedCP(xc, sc, 0.1).fit_target(xt)
    wcov = (st <= w.q(xt)).mean()
    assert split < 0.85 and abs(wcov - 0.9) < abs(split - 0.9) and wcov > 0.86


def test_cqr_coverage():
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 1, (6000, 2))
    y = X[:, 0] + rng.normal(0, 0.05 + 0.2 * X[:, 1])
    m = CQR({"n_estimators": 100, "num_leaves": 15, "learning_rate": 0.1, "verbose": -1, "random_state": 0})
    m.fit(X[:3000], y[:3000]).calibrate(X[3000:4500], np.zeros(1500), y[3000:4500])
    lo, hi = m.interval(X[4500:], np.zeros(1500))
    cov = ((y[4500:] >= lo) & (y[4500:] <= hi)).mean()
    assert 0.86 <= cov <= 0.95
    assert np.std(hi - lo) > 0.01        # adaptive width


def test_gate_logic_and_metrics():
    alarm = np.array([0, 1, 1, 1, 0], bool)
    y_obs = np.array([0.2, 0.9, np.nan, 0.21, 0.2])
    yhat = np.array([0.2, 0.21, 0.22, 0.35, 0.2])
    halfw = np.array([0.01, 0.01, 0.05, 0.01, 0.01])
    locf = np.full(5, 0.2)
    out, st = G.gated(alarm, y_obs, yhat, halfw, locf, tau_w=0.02, tau_d=0.05)
    assert list(st) == [0, 1, 2, 2, 0]
    assert out[1] == 0.21 and np.isnan(out[2]) and np.isnan(out[3]) and out[0] == 0.2
    truth = np.array([0.2, 0.2, 0.21, 0.21, 0.2])
    fault = np.array([0, 1, 1, 0, 0], bool)
    m = G.repair_metrics(out, st, truth, fault, np.ones(5, bool))
    assert abs(m["rmse_fault"] - 0.01) < 1e-9 and m["unresolved_fault"] == 0.5
    assert abs(m["review_burden_normal"] - 1 / 3) < 1e-9
    o2, s2 = G.always(alarm, y_obs, locf)
    assert np.allclose(o2, [0.2, 0.2, 0.2, 0.2, 0.2])


def test_tune_gate_respects_constraints():
    def ev(tw, td):
        return {"rmse_fault": 1 / (1 + tw + td), "review_burden_normal": 0.1 - tw, "mae_normal": 0.001}
    best, rows, feas = G.tune_gate(ev, [0.01, 0.05, 0.08], [0.01, 0.1])
    assert feas and best["tau_w"] == 0.08 and best["tau_d"] == 0.1 and len(rows) == 6


def test_risk_aware_repairs_with_locf_or_abstains():
    alarm = np.array([0, 1, 1, 1], bool)
    y_obs = np.array([0.2, 0.9, 0.9, np.nan])
    yrf = np.array([0.2, 0.205, 0.30, 0.2])
    locf = np.array([0.2, 0.2, 0.2, np.nan])
    out, st = G.risk_aware(alarm, y_obs, yrf, locf, tau_r=0.01)
    assert list(st) == [0, 1, 2, 2]
    assert out[0] == 0.2 and out[1] == 0.2 and np.isnan(out[2]) and np.isnan(out[3])
