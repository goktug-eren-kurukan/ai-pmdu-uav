"""The C reference (firmware_ref/) must reproduce Python features and alarms. Needs GCC or Zig."""
import json, os, pickle, subprocess
from pathlib import Path
from scripts import c_replay
import numpy as np
import pytest
from pmdu import detectors as D
from pmdu.features import extract
from pmdu.sim import simulate_flight, FlightConfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not c_replay.compiler(), reason="GCC or Zig required")


@pytest.fixture(scope="module")
def executable(tmp_path_factory):
    return c_replay.build(tmp_path_factory.mktemp("pmdu"))


def test_c_matches_python_on_fault_flight(executable):
    d = simulate_flight(FlightConfig(seed=777, duration_s=120, fault="esc_friction", fault_onset_s=40,
                                     fault_ramp_s=40, severity=1.2))
    X, _, _ = extract(d, json.load(open(os.path.join(ROOT, "out", "calibration.json")))["s1000_6s"])
    C = c_replay.run(executable, d)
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
def test_c_alarm_flags_match_python_every_window(tag, cfg, executable):
    """Every window's alarm flag from C equals the Python/TFLite INT8 reference saved by export_mcu,
    and the sub-system named during alarms agrees in at least 99 % of alarm windows."""
    ref = np.load(os.path.join(ROOT, "out", "mcu_reference.npz"))
    d = simulate_flight(FlightConfig(**cfg))
    C = c_replay.run(executable, d)
    alarm_c, group_c = C[:, 36].astype(int), C[:, 37].astype(int)
    alarm_py, expl_py = ref[f"{tag}_alarm"].astype(int), ref[f"{tag}_explanation"].astype(int)
    assert len(alarm_c) == len(alarm_py)
    assert np.array_equal(alarm_c, alarm_py)
    assert np.array_equal(C[:, 49].astype(bool), D.latch(alarm_c > 0))     # board latch = Python definition
    if alarm_py.any():
        on = alarm_py > 0
        assert np.mean(group_c[on] == expl_py[on]) >= 0.99


def test_command_time_matching(tmp_path):
    checker = c_replay.build(tmp_path, Path(__file__).with_name("check_timing.c"))
    subprocess.run([checker], check=True)


@pytest.mark.parametrize("seed,fault", [(31064, "esc_oscillation"), (31005, "connector_intermittent")])
def test_c_source_matches_python_on_identical_int8_evidence(executable, seed, fault):
    from scripts.flight_replay import Prediction
    from scripts.source_study import recent_source
    from scripts.stable_source import branch_evidence, stable_source
    data = simulate_flight(FlightConfig(seed=seed, fault=fault, duration_s=360))
    c = c_replay.run(executable, data)
    out = Path(ROOT) / "out"
    rules = pickle.loads((out / "models/physics_rules.pkl").read_bytes())
    physics = D.PhysicsRules()
    physics.stats, physics.tau = rules["rules"], rules["tau"]
    tau = json.loads((out / "mcu_check.json").read_text())["tau_ae_int8"]
    p = Prediction({"physics_rules": c[:, 32]}, physics.normalized(c[:, :32].astype(np.float32)),
                   c[:, 39].astype(int), c[:, 33] / tau)
    alarm = c[:, 36].astype(bool)
    assert alarm.any()
    labels = branch_evidence(p, recent_source(p), alarm)
    expected = stable_source(labels, alarm)
    np.testing.assert_array_equal(c[alarm, 37], expected[alarm])
    assert np.all(c[alarm & (c[:, 37] == -1), 38] == -2)


def test_replay_keeps_subsecond_warnings_and_source_changes():
    from scripts.ui_data import sample_indices
    alarm = np.zeros(13, dtype=bool)
    alarm[2:5] = True
    labels = np.zeros(13, dtype=int)
    labels[3] = -1
    assert sample_indices(alarm, labels).tolist() == [0, 2, 3, 4, 5, 10, 12]
