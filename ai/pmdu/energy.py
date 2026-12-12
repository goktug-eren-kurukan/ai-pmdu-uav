"""
pmdu.energy — energy-state estimator (deterministic, not ML): CDR §7.2, ER-7.

Runs at 10 Hz on the window means already computed for the features:
  * SoC at power-up from the rested open-circuit voltage (OCV table)
  * coulomb counting with the configured capacity
  * optional weak correction towards the sag-compensated voltage (OCV observer), only while the
    current is steady — this limits drift when the configured capacity is wrong (aged pack)
  * remaining time to the reserve SoC = remaining charge / recent average current, reported only after
    the vehicle has been armed for min_armed_s (the average current is not yet meaningful during take-off);
    every new arming starts this again, so a second take-off on the same pack does not reuse the old average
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
        self.was_armed = False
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
        if armed and not self.was_armed:      # new arming: restart the current average and the warm-up
            self.i_avg = self.w = 0.0
            self.n_armed = 0
        self.was_armed = bool(armed)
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


def learn_capacity(vm, im, r, armed, n_cells, rest_min_s=180.0, avg_s=5.0, min_swing=0.30, r_tail_s=60.0):
    """Pack capacity [Ah] from one complete flight, using only what the board measures.

    Inputs are the 10 Hz window means the features already use: pack voltage vm, measured pack current im
    (with its offset and noise), the in-flight resistance estimate r and the armed flag.
      * SoC before take-off: rested OCV from the windows before arming
      * SoC after landing: OCV from the last avg_s of a ground rest of at least rest_min_s (RC branch relaxed)
      * both OCV readings are corrected for the small avionics current with the in-flight resistance
      * charge: measured current integrated between the two readings
    Returns None when the flight cannot be used (no rest before or after, or SoC swing below min_swing).
    """
    vm, im, r, armed = (np.asarray(a, float) for a in (vm, im, r, armed))
    ka = np.flatnonzero(armed > 0)
    if ka.size == 0 or ka[0] < 5:
        return None
    k0, k1 = int(ka[0]), int(ka[-1])
    n_avg = int(round(avg_s / WIN_S))
    if len(vm) - (k1 + 1) < rest_min_s / WIN_S:
        return None
    tail = ka[-int(round(r_tail_s / WIN_S)):]
    r_pack = float(np.median(r[tail]))
    pre = slice(0, k0)
    post = slice(len(vm) - n_avg, len(vm))
    s0 = float(soc_from_ocv(np.mean(vm[pre] + im[pre] * r_pack) / n_cells))
    s1 = float(soc_from_ocv(np.mean(vm[post] + im[post] * r_pack) / n_cells))
    a, b = k0 // 2, len(vm) - n_avg // 2          # mid-points of the two readings
    ah = float(im[a:b].sum() * WIN_S / 3600.0)
    if s0 - s1 < min_swing:
        return None
    return ah / (s0 - s1)
