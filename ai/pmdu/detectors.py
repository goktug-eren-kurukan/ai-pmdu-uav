"""
pmdu.detectors — every detector returns one anomaly score per 100 ms window.

Fixed (not tuned to a false-alarm target, as in today's products):
  B1 'fixed_thresholds'  raw per-cell voltage + eFuse-style current limits
  B2 'sag_compensated'   ArduPilot-style sag-compensated voltage + the same limits
Tuned at the SAME false-alarm target (CDR ER-6):
  B3 'physics_rules'     hand-written engineering rules (residuals, ripple, dips, R_int)
  B4 'zscore_max'        largest |z| over all features
  B5 'isolation_forest'
  AI 'autoencoder'       dense autoencoder 30-16-8-16-30, trained on nominal windows only
"""
from __future__ import annotations
import numpy as np
from .features import FEATURE_NAMES, GROUPS

F = {n: i for i, n in enumerate(FEATURE_NAMES)}


Z_CLIP = 8.0                       # standardized inputs are clipped to +-Z_CLIP (also on the MCU)
SD_MIN = {"v_dip_cnt": 1.0}        # count features that are ~always 0 in nominal data: 1 count = 1 sd


class Standardizer:
    """z = clip((x - mu) / sd, -Z_CLIP, Z_CLIP).
    sd has a floor so that a feature that never moves in nominal training data (v_dip_cnt) cannot
    turn a single event into z ~ 1e8; the clip keeps the INT8 input scale fine-grained."""
    def fit(self, X):
        self.mu = X.mean(0)
        floor = np.array([SD_MIN.get(n, 1e-3) for n in FEATURE_NAMES]) + 0.01 * np.abs(self.mu)
        self.sd = np.maximum(X.std(0), floor)
        return self

    def __call__(self, X):
        return np.clip((X - self.mu) / self.sd, -Z_CLIP, Z_CLIP)


# ----------------------------------------------------------------- fixed baselines
def fixed_thresholds(X):
    s = np.zeros(len(X))
    s = np.maximum(s, (X[:, F["v_cell_min"]] < 3.50))
    s = np.maximum(s, (X[:, F["ia_mean"]] > 40) | (X[:, F["ib_mean"]] > 40))
    s = np.maximum(s, X[:, F["i_cam_mean"]] > 1.0)          # camera eFuse limit
    s = np.maximum(s, X[:, F["i_fc_mean"]] > 2.5)           # FC eFuse limit
    s = np.maximum(s, np.abs(X[:, F["v_fc_mean"]] - 5.2) > 0.4)
    return s.astype(float)


def sag_compensated(X):
    """ArduPilot-style: compare the sag-compensated cell voltage, plus the same current limits."""
    s = (X[:, F["v_cell_comp"]] < 3.60)
    s = s | (X[:, F["ia_mean"]] > 40) | (X[:, F["ib_mean"]] > 40)
    s = s | (X[:, F["i_cam_mean"]] > 1.0) | (X[:, F["i_fc_mean"]] > 2.5)
    s = s | (np.abs(X[:, F["v_fc_mean"]] - 5.2) > 0.4)
    return s.astype(float)


# ----------------------------------------------------------------- physics rules (tuned)
# Floor on a rule's scale: a count that is always 0 in nominal data (voltage dips) would otherwise get MAD ~ 1e-6,
# and a single event would score ~1e12. With the floor one dip = 1 unit of scale.
RULE_MAD_MIN = {"voltage dips": 1.0}
RULE_TAU_MIN = 3.0   # a rule never alarms below 3 scale units, even if validation never moved it

RULES = {
    # name: (function of X, side)   'hi' -> large values are bad, 'abs' -> both sides
    "R_int high": (lambda X: X[:, F["r_pack_mohm"]], "hi"),
    "R_int drift": (lambda X: X[:, F["r_drift_mohm"]], "hi"),
    "voltage dips": (lambda X: X[:, F["v_dip_cnt"]], "hi"),
    "ESC A residual": (lambda X: X[:, F["ia_resid"]], "abs"),
    "ESC B residual": (lambda X: X[:, F["ib_resid"]], "abs"),
    "ESC A-B residual": (lambda X: X[:, F["ia_resid"]] - X[:, F["ib_resid"]], "abs"),
    "ESC A oscillation": (lambda X: X[:, F["ia_lfo"]] / (X[:, F["ia_mean"]] + 1.0), "hi"),
    "ESC B oscillation": (lambda X: X[:, F["ib_lfo"]] / (X[:, F["ib_mean"]] + 1.0), "hi"),
    "FC rail voltage": (lambda X: X[:, F["v_fc_mean"]], "abs"),
    "FC rail ripple": (lambda X: X[:, F["v_fc_rip"]], "hi"),
    "camera power": (lambda X: X[:, F["p_cam_mean"]], "hi"),
    "camera rail error": (lambda X: X[:, F["v_cam_err"]], "abs"),
    "pack current residual": (lambda X: X[:, F["ipack_resid"]], "abs"),
}


class PhysicsRules:
    """Hand-written rules. Each rule is scaled by robust nominal statistics and gets ITS OWN
    threshold (zero alarms on the nominal validation flights, same persistence logic).
    Combined score = worst rule / its threshold, so the alarm threshold is 1."""
    def fit(self, X):
        self.stats = {}
        for k, (f, side) in RULES.items():
            v = f(X)
            med = np.median(v)
            mad = max(np.median(np.abs(v - med)) * 1.4826, RULE_MAD_MIN.get(k, 1e-3 * abs(med) + 1e-6))
            self.stats[k] = (med, mad, side)
        self.tau = {k: 1.0 for k in RULES}
        return self

    def rule_scores(self, X):
        out = {}
        for k, (f, side) in RULES.items():
            med, mad, s = self.stats[k]
            z = (f(X) - med) / mad
            out[k] = np.abs(z) if s == "abs" else z
        return out

    def normalized(self, X):
        """Each rule's score divided by its own threshold (1 = that rule's alarm level)."""
        return {k: v / self.tau[k] for k, v in self.rule_scores(X).items()}

    def tune(self, X_val, fid_val, margin=1.02, M=3, allow=0):
        """Each rule's scale: above all but `allow` healthy calibration flights (see train_eval.CAL_ALLOW)."""
        rs = self.rule_scores(X_val)
        for k, v in rs.items():
            peaks = np.sort([np.max(run_min(smooth(v[fid_val == f]), M)) for f in np.unique(fid_val)])
            worst = peaks[-(allow + 1)] if len(peaks) > allow else peaks[-1]
            self.tau[k] = max(worst * margin, RULE_TAU_MIN)   # never below 3 robust-z units
        return self

    def __call__(self, X):
        rs = self.rule_scores(X)
        return np.max(np.vstack([rs[k] / self.tau[k] for k in RULES]), axis=0)


# ----------------------------------------------------------------- autoencoder
def build_autoencoder(n_in, h1=16, h2=8):
    import tensorflow as tf
    inp = tf.keras.Input((n_in,))
    x = tf.keras.layers.Dense(h1, activation="relu")(inp)
    x = tf.keras.layers.Dense(h2, activation="relu")(x)
    x = tf.keras.layers.Dense(h1, activation="relu")(x)
    out = tf.keras.layers.Dense(n_in)(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(2e-3), loss="mse")
    return m


def group_errors(Z, R):
    """Per-group squared reconstruction error: which part of the system looks wrong."""
    e = (Z - R) ** 2
    return {g: e[:, [F[n] for n in names]].mean(1) for g, names in GROUPS.items() if g != "context"}


# ----------------------------------------------------------------- alarm logic
def smooth(s, k=5):
    """Moving average over k windows (0.5 s), causal — same for every tuned detector."""
    c = np.cumsum(np.r_[np.zeros(k), s])
    out = (c[k:] - c[:-k]) / k
    out[: k - 1] = s[: k - 1]
    return out


def run_min(s, M=3):
    """Value that must be exceeded for an alarm: s > tau for M consecutive windows <=> runmin > tau."""
    if len(s) < M:
        return np.full(len(s), -np.inf)        # too short for M consecutive windows: no alarm possible
    w = np.lib.stride_tricks.sliding_window_view(s, M).min(1)
    return np.r_[np.full(M - 1, -np.inf), w]


def first_alarm(score, tau, M=3, start=0):
    rm = run_min(score, M)
    idx = np.flatnonzero(rm[start:] > tau)
    return None if idx.size == 0 else int(idx[0] + start)


def alarm_onsets(score, tau, M=3):
    """Indices where an alarm event starts (rising edge of the persisted alarm condition)."""
    a = run_min(score, M) > tau
    return np.flatnonzero(a & ~np.r_[False, a[:-1]])


def first_new_alarm(score, tau, start, M=3):
    """First alarm event that STARTS at or after `start`. An alarm already running before `start`
    does not count as a detection at `start`."""
    on = alarm_onsets(score, tau, M)
    on = on[on >= start]
    return None if on.size == 0 else int(on[0])


LATCH = 100   # windows (10 s): an alarm episode is held this long after the raw alarm drops (PMDU_LATCH in C)


def latch(alarm, n=LATCH):
    """Alarm-episode flag, the same rule as the board (pmdu_step: result.latched): set while the raw alarm is
    set and for n windows after it drops. A raw alarm within those n windows continues the same episode."""
    alarm = np.asarray(alarm, bool)
    out = np.zeros(len(alarm), bool)
    hold = 0
    for k, a in enumerate(alarm):
        if a:
            hold = n
        out[k] = a or hold > 0
        if not a and hold > 0:
            hold -= 1
    return out


def episodes(alarm, n=LATCH):
    """Start index of every alarm episode (rising edges of latch(alarm)). ER-6 counts these."""
    e = latch(alarm, n)
    return np.flatnonzero(e & ~np.r_[False, e[:-1]])


def count_alarm_events(score, tau, M=3, refractory=LATCH):
    """Number of alarm episodes (see latch): re-triggers within 10 s after an alarm ends are the same episode."""
    return int(len(episodes(run_min(score, M) > tau, refractory)))


# ----------------------------------------------------------------- explanation
ESC_GROUPS = ("ESC A", "ESC B", "ESC balance")


def esc_branch(rule_norm):
    """0 = ESC A, 1 = ESC B: the branch whose residual/oscillation rule is higher (rule_norm from PhysicsRules.normalized).
    Given that the fault is known to be in the ESC family, this picks the right branch in >99% of AE-alarmed windows
    on simulated ESC faults (AE alone: 61-70%). End-to-end explanation accuracy: scripts/explain_eval.py."""
    a = np.maximum(rule_norm["ESC A residual"], rule_norm["ESC A oscillation"])
    b = np.maximum(rule_norm["ESC B residual"], rule_norm["ESC B oscillation"])
    return np.where(a >= b, 0, 1)


def explain(ae_top, rule_norm, groups):
    """Final 'which sub-system' answer: the AE's group, with the ESC branch taken from the rules."""
    ia, ib = groups.index("ESC A"), groups.index("ESC B")
    esc = np.isin(ae_top, [groups.index(g) for g in ESC_GROUPS])
    out = np.array(ae_top, copy=True)
    br = esc_branch(rule_norm)
    out[esc] = np.where(br[esc] == 0, ia, ib)
    return out


RULE_GROUP = {   # sub-system each rule points to; ESC rules resolve to a branch with esc_branch
    "R_int high": "battery", "R_int drift": "battery", "voltage dips": "battery",
    "ESC A residual": "ESC", "ESC B residual": "ESC", "ESC A-B residual": "ESC",
    "ESC A oscillation": "ESC", "ESC B oscillation": "ESC",
    "FC rail voltage": "FC rail", "FC rail ripple": "FC rail",
    "camera power": "camera rail", "camera rail error": "camera rail",
    "pack current residual": "pack current",
}


def explain_driver(ae_top, rule_norm, groups, rules_score, ae_score_norm):
    """Explanation by the branch that drives the hybrid score H = max(R, A/tau_AE).
    If the (smoothed) rule term is the larger one, name the sub-system of the highest rule; otherwise use
    explain() (AE group, ESC branch from the rules). rules_score / ae_score_norm are the smoothed terms of H."""
    names = list(RULE_GROUP)
    top_rule = np.argmax(np.vstack([rule_norm[k] for k in names]), 0)
    br = esc_branch(rule_norm)
    ia, ib = groups.index("ESC A"), groups.index("ESC B")
    from_rules = np.array([groups.index(RULE_GROUP[names[j]]) if RULE_GROUP[names[j]] != "ESC"
                           else (ia if b == 0 else ib) for j, b in zip(top_rule, br)], dtype=int)
    out = explain(ae_top, rule_norm, groups)
    use = np.asarray(rules_score) >= np.asarray(ae_score_norm)
    out[use] = from_rules[use]
    return out
