import numpy as np
import pytest

from scripts.alarm_stress import CASES, COMMANDS, METHODS, perturb, study


def test_no_changes_to_original_data():
    data = {"meta": {"seed": 17}, "i_pack": np.zeros(100000, np.float32)}
    assert perturb(data, "baseline") == data
    noisy = perturb(data, "noise_3x")["i_pack"]
    np.testing.assert_array_equal(noisy, perturb(data, "noise_3x")["i_pack"])
    assert np.std(noisy) == pytest.approx(0.06 * np.sqrt(8), rel=0.02)
    assert not data["i_pack"].any()
    assert noisy.dtype == data["i_pack"].dtype


@pytest.mark.parametrize("delay, steps", [(20, 1), (60, 3), (100, 5)])
def test_delay_uses_only_past_commands(delay, steps):
    data = {k: np.arange(10) + i for i, k in enumerate(COMMANDS)}
    data["armed_c"] = np.arange(10)
    result = perturb(data, f"delay_{delay}ms")
    for name in COMMANDS:
        np.testing.assert_array_equal(result[name][steps:], data[name][:-steps])
        assert (result[name][:steps] == data[name][0]).all()
    np.testing.assert_array_equal(result["armed_c"], data["armed_c"])


def test_existing_alarm_is_not_a_detection():
    def row(seed, fault, scores):
        f = dict(seed=seed, fault=fault, n_win=len(scores), branch=None, onset_s=0.4, ramp_s=2)
        cases = {c: ({m: scores for m in METHODS}, np.zeros(len(scores), int)) for c in CASES}
        return f, cases

    rows = [row(1, None, np.zeros(12)), row(2, "sensor_drift", np.ones(12))]
    report = study(rows, {m: 0.5 for m in METHODS})
    hybrid = report["cases"]["baseline"]["hybrid_rules_ae"]
    assert hybrid["preonset_false_alarm_events"] == 1
    assert hybrid["detected"] == hybrid["first_source_available"] == 0
    assert hybrid["median_delay_s"] is None
    assert hybrid["nominal_false_alarm_events"] == 0
