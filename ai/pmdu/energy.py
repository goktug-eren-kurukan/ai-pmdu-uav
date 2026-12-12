"""
pmdu.energy — energy-state estimator (deterministic, not ML): CDR §7.2, ER-7.

Runs at 10 Hz on the window means already computed for the features:
  * SoC at power-up from the rested open-circuit voltage (OCV table)
  * coulomb counting with the configured capacity
  * optional weak correction towards the sag-compensated voltage (OCV observer), only while the
    current is steady — this limits drift when the configured capacity is wrong (aged pack)
  * remaining time to the reserve SoC = remaining charge / recent average current, reported only after
    the vehicle has been armed for min_armed_s (the average current is not yet meaningful during take-off)
"""
from __future__ import annotations
import numpy as np
from .sim import soc_from_ocv, ocv_cell

WIN_S = 0.1


class EnergyEstimator:
    def __init__(self, n_cells, cap_conf_ah, soc_reserve=0.10, gain=0.0, i_avg_tau_s=60.0, min_armed_s=20.0):
        self.n = n_cells
        self.q = cap_conf_ah
        self.res = soc_reserve
        self.gain = gain                     # 0 -> pure coulomb counting
        self.a = np.exp(-WIN_S / i_avg_tau_s)
        self.soc = None
        self.i_avg = 0.0
        self.w = 0.0                         # EMA weight so far, for bias correction
        self.n_armed = 0
        self.min_armed = int(round(min_armed_s / WIN_S))

    def step(self, vm, im, r_est, armed):
        if self.soc is None:                 # first window: rested pack, current ~0
            self.soc = float(soc_from_ocv(vm / self.n))
        self.soc -= im * WIN_S / 3600.0 / self.q
        if self.gain > 0 and armed and r_est > 0:
            ocv_est = (vm + im * r_est) / self.n
            soc_v = float(soc_from_ocv(ocv_est))
            self.soc += self.gain * (soc_v - self.soc)
        self.soc = min(max(self.soc, 0.0), 1.0)
        if armed:
            # exponential average started from zero and bias-corrected, so the first armed window
            # (motors still spooling up) does not dominate the average for minutes
            self.i_avg = self.a * self.i_avg + (1 - self.a) * im
            self.w = self.a * self.w + (1 - self.a)
            self.n_armed += 1
        i_avg = self.i_avg / self.w if self.w > 0 else 0.0
        ok = self.n_armed >= self.min_armed and i_avg > 1.0
        t_rem = (self.soc - self.res) * self.q * 3600.0 / i_avg if ok else float("nan")
        return self.soc, max(t_rem, 0.0) if t_rem == t_rem else t_rem
