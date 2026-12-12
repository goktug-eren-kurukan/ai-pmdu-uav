"""Energy estimator inputs: capacity learning uses measured channels only, and the simulator's SoC is
drained by the same current it reports."""
import json
import os

import numpy as np
import pytest

from pmdu.energy import learn_capacity
from pmdu.features import extract
from pmdu.sim import FlightConfig, simulate_flight

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def rested_flight():
    d = simulate_flight(FlightConfig(seed=7, duration_s=480, cap_ah=12.0, soc0=1.0, rest_s=180,
                                     converge_battery=True))
    cal = json.load(open(os.path.join(ROOT, "out", "calibration.json")))["s1000_6s"]
    return d, cal


def test_converged_battery_soc_matches_reported_current(rested_flight):
    d, _ = rested_flight
    soc = d["truth"]["soc"].astype(float)
    i = d["truth"]["i_tot"].astype(float)
    drained = i.sum() / 5000 / 3600 / 12.0
    assert 1.0 - soc[-1] == pytest.approx(drained, rel=1e-3)


def test_capacity_learned_without_truth(rested_flight):
    d, cal = rested_flight
    board = {k: v for k, v in d.items() if k != "truth"}       # the board never sees the simulator's truth
    _, _, armed, aux = extract(board, cal, return_aux=True)
    cap = learn_capacity(aux["vm"], aux["im"], aux["r"], armed, d["n_cells"])
    assert cap == pytest.approx(12.0, rel=0.02)


def test_capacity_learning_needs_a_ground_rest(rested_flight):
    d, cal = rested_flight
    _, _, armed, aux = extract(d, cal, return_aux=True)
    cut = len(armed) - 1000                                     # keep only 80 s of the 180 s rest
    assert learn_capacity(aux["vm"][:cut], aux["im"][:cut], aux["r"][:cut], armed[:cut], d["n_cells"]) is None


def test_capacity_learning_rejects_a_small_soc_swing():
    n = 3000
    armed = np.zeros(n); armed[50:1000] = 1
    vm = np.full(n, 6 * 4.1)                                    # flat voltage: no usable SoC swing
    im = np.where(armed > 0, 20.0, 1.0)
    assert learn_capacity(vm, im, np.full(n, 0.02), armed, 6) is None


def test_second_take_off_restarts_the_remaining_time_warm_up():
    from pmdu.energy import EnergyEstimator
    est = EnergyEstimator(n_cells=6, cap_conf_ah=16.0)
    first = [est.step(23.0, 45.0, 0.02, armed=True)[1] for _ in range(600)]
    assert np.isfinite(first[-1])
    for _ in range(300):                                        # landed, motors off, avionics on
        est.step(23.5, 1.5, 0.02, armed=False)
    second = [est.step(23.0, 3.0 if k < 50 else 45.0, 0.02, armed=True)[1] for k in range(400)]
    assert all(np.isnan(second[:199])) and np.isfinite(second[199])
    assert second[-1] < 2000                                    # the spool-up current does not dominate
