"""Fast unit tests (no TensorFlow, no data set): python -m pytest -q"""
import json, os
import numpy as np
import pytest
from pmdu import detectors as D
from pmdu.features import FEATURE_NAMES, extract
from pmdu.sim import simulate_flight, FlightConfig, FAULT_TYPES
from pmdu.energy import EnergyEstimator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAL = json.load(open(os.path.join(ROOT, "out", "calibration.json")))["s1000_6s"]


@pytest.fixture(scope="module")
def short_flight():
    return simulate_flight(FlightConfig(seed=4242, duration_s=60))


def test_simulator_is_deterministic():
    a = simulate_flight(FlightConfig(seed=7, duration_s=60))
    b = simulate_flight(FlightConfig(seed=7, duration_s=60))
    assert np.array_equal(a["v_pack"], b["v_pack"])


def test_seven_fault_types():
    assert len(FAULT_TYPES) == 7


def test_features_shape_and_finite(short_flight):
    X, y, armed = extract(short_flight, CAL)
    assert X.shape[1] == len(FEATURE_NAMES) == 32
    assert X.shape[0] == len(short_flight["v_pack"]) // 500
    assert np.isfinite(X).all()
    assert y.sum() == 0                      # nominal flight: no fault labels


def test_fault_flight_is_labelled():
    d = simulate_flight(FlightConfig(seed=11, duration_s=80, fault="esc_oscillation", fault_onset_s=30,
                                     fault_ramp_s=20, severity=1.0))
    _, y, _ = extract(d, CAL)
    assert y[:250].sum() == 0 and y[350:].all()


def test_standardizer_floor_and_clip():
    X = np.random.default_rng(0).normal(size=(1000, 32))
    X[:, FEATURE_NAMES.index("v_dip_cnt")] = 0.0          # never moves in nominal data
    s = D.Standardizer().fit(X)
    assert s.sd[FEATURE_NAMES.index("v_dip_cnt")] >= 1.0
    Xt = X[:5].copy(); Xt[:, 0] = 1e9
    Z = s(Xt)
    assert np.abs(Z).max() <= D.Z_CLIP


def test_smooth_is_causal_moving_average():
    s = np.arange(10, dtype=float)
    out = D.smooth(s, 5)
    assert np.allclose(out[:4], s[:4]) and out[4] == pytest.approx(2.0) and out[9] == pytest.approx(7.0)


def test_alarm_needs_three_consecutive_windows():
    s = np.array([0, 2, 2, 0, 2, 2, 2, 0], dtype=float)
    assert D.first_alarm(s, 1.0, M=3) == 6
    assert D.first_alarm(np.array([0, 2, 0, 2, 0.]), 1.0, M=3) is None


def test_alarm_events_refractory():
    s = np.zeros(400); s[10:20] = 2; s[50:60] = 2; s[300:310] = 2
    assert D.count_alarm_events(s, 1.0, M=3, refractory=100) == 2


def test_esc_branch_from_rules():
    rn = {"ESC A residual": np.array([3.0, 0.1]), "ESC A oscillation": np.array([0.2, 0.3]),
          "ESC B residual": np.array([0.5, 0.2]), "ESC B oscillation": np.array([0.1, 4.0])}
    assert D.esc_branch(rn).tolist() == [0, 1]
    groups = [g for g in D.GROUPS if g != "context"]
    top = np.array([groups.index("ESC balance"), groups.index("ESC A")])
    out = D.explain(top, rn, groups)
    assert [groups[i] for i in out] == ["ESC A", "ESC B"]


def test_energy_coulomb_counting():
    est = EnergyEstimator(n_cells=6, cap_conf_ah=10.0)
    est.step(6 * 4.2, 0.0, 0.0, False)                    # rested full pack
    soc0 = est.soc
    for _ in range(3600 * 10):                            # 1 hour at 1 A in 0.1 s steps
        est.step(6 * 4.0, 1.0, 0.0, True)
    assert soc0 - est.soc == pytest.approx(0.1, abs=1e-3)  # 1 Ah of 10 Ah


# --- event-definition tests (protocol v3) ---
def test_two_windows_above_threshold_do_not_alarm():
    s = np.zeros(20); s[5:7] = 5.0
    assert D.first_new_alarm(s, 1.0, start=0) is None


def test_alarm_running_before_onset_is_not_a_detection():
    s = np.zeros(40); s[5:30] = 5.0            # one continuous alarm that starts before onset (index 20)
    assert D.first_new_alarm(s, 1.0, start=20) is None
    s[33:37] = 5.0                              # a new event after onset is a detection
    assert D.first_new_alarm(s, 1.0, start=20) == 35


def test_single_spike_spread_by_smoothing_is_one_event():
    s = np.zeros(22); s[8] = 1e12
    sm = D.smooth(s, 5)
    assert len(D.alarm_onsets(sm, 1.0)) == 1 and D.count_alarm_events(sm, 1.0) == 1


def test_short_sequence_never_alarms():
    assert not (D.run_min(np.array([9.0, 9.0]), 3) > 1).any()


def test_voltage_dip_rule_has_a_scale_floor():
    X = np.random.default_rng(1).normal(size=(500, 32)); X[:, FEATURE_NAMES.index("v_dip_cnt")] = 0
    pr = D.PhysicsRules().fit(X)
    assert pr.stats["voltage dips"][1] >= 1.0
