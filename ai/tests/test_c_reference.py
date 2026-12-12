"""The C reference (firmware_ref/) must reproduce Python features and alarms. Needs gcc."""
import json, os, pickle, shutil, subprocess, tempfile
import numpy as np
import pytest
from pmdu import detectors as D
from pmdu.features import extract, WIN, CMD_PER_WIN
from pmdu.sim import simulate_flight, FlightConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FW = os.path.join(ROOT, "firmware_ref")
pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")


def _run_c(d, n_cells, cam):
    X, _, _ = extract(d, json.load(open(os.path.join(ROOT, "out", "calibration.json")))["s1000_6s"])
    nw = len(X)
    raw = np.zeros((nw, 10 * WIN + 4 * CMD_PER_WIN), np.float32)
    for j, k in enumerate(("v_pack", "i_pack", "i_esc_a", "i_esc_b", "i_fc", "v_fc", "i_tel", "i_cam", "v_cam", "t_board")):
        raw[:, j * WIN:(j + 1) * WIN] = np.asarray(d[k][:nw * WIN]).reshape(nw, WIN)
    o = 10 * WIN
    for j, k in enumerate(("cmd_a", "cmd_b", "cmd_mean", "cmd_p15")):
        raw[:, o + j * 5:o + (j + 1) * 5] = np.asarray(d[k][:nw * 5]).reshape(nw, 5)
    with tempfile.TemporaryDirectory() as t:
        exe, tv, csv = os.path.join(t, "pmdu_test"), os.path.join(t, "tv.bin"), os.path.join(t, "out.csv")
        subprocess.run(["gcc", "-O2", "-std=c99", "-o", exe, os.path.join(FW, "test_main.c"), os.path.join(FW, "pmdu_ai.c"), "-lm"], check=True)
        open(tv, "wb").write(np.array([nw, n_cells], np.int32).tobytes() + np.array([cam], np.float32).tobytes() + raw.tobytes())
        subprocess.run([exe, tv, csv], check=True, capture_output=True)
        return X, np.loadtxt(csv, delimiter=",", skiprows=1)


def test_c_matches_python_on_fault_flight():
    d = simulate_flight(FlightConfig(seed=777, duration_s=120, fault="esc_friction", fault_onset_s=40,
                                     fault_ramp_s=40, severity=1.2))
    X, C = _run_c(d, d["n_cells"], d["cam_sp"])
    rel = np.abs(C[:, :32] - X) / (np.abs(X) + 1e-3)
    assert np.median(rel) < 1e-4 and np.percentile(rel, 99.9) < 0.02   # float32 on the MCU vs float64
    # rules score in C equals the Python rules score (smoothed, normalised)
    r = pickle.load(open(os.path.join(ROOT, "out", "models", "physics_rules.pkl"), "rb"))
    pr = D.PhysicsRules(); pr.stats = r["rules"]; pr.tau = r["tau"]
    assert np.max(np.abs(C[:, 32] - D.smooth(pr(X)))) < 1e-2


@pytest.mark.parametrize("tag,cfg", [
    ("nominal", dict(seed=90001, duration_s=150)),
    ("esc_oscillation", dict(seed=90002, duration_s=150, fault="esc_oscillation", fault_onset_s=50,
                             fault_ramp_s=40, severity=1.0))])
def test_c_alarm_flags_match_python_every_window(tag, cfg):
    """Every window's alarm flag from C equals the Python/TFLite INT8 reference saved by export_mcu,
    and the sub-system named during alarms agrees in at least 99 % of alarm windows."""
    ref = np.load(os.path.join(ROOT, "out", "mcu_reference.npz"))
    d = simulate_flight(FlightConfig(**cfg))
    _, C = _run_c(d, d["n_cells"], d["cam_sp"])
    alarm_c, group_c = C[:, 36].astype(int), C[:, 37].astype(int)
    alarm_py, expl_py = ref[f"{tag}_alarm"].astype(int), ref[f"{tag}_explanation"].astype(int)
    assert len(alarm_c) == len(alarm_py)
    assert np.array_equal(alarm_c, alarm_py)
    if alarm_py.any():
        on = alarm_py > 0
        assert np.mean(group_c[on] == expl_py[on]) >= 0.99
