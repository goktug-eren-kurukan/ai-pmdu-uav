"""
pmdu.features — window features that the STM32 can compute with simple sums.

One window = 100 ms = 500 raw samples at 5 kHz. Every feature uses only:
mean, min/max, standard deviation, first-difference RMS, 10 ms block means,
a few divisions, and two slow exponential averages carried between windows
(internal resistance estimate). firmware_ref/pmdu_features.c implements the
same arithmetic in C and is checked against this file (scripts/export_mcu.py).
"""
from __future__ import annotations
import numpy as np

WIN = 500          # samples per window (100 ms at 5 kHz)
SUB = 50           # 10 ms sub-blocks for the low-frequency oscillation feature
DI_MIN = 1.5       # A, minimum current step for an internal-resistance update
R_ALPHA = 0.05     # EMA weight for the internal-resistance estimate
DIP_FRAC = 0.012   # a sample is a "dip" if it is 1.2 % below the window mean
LAG_MIX = 0.5      # motor current lags the command by ~60 ms: use 0.5*this + 0.5*previous window
R_REF_WIN = 600    # armed windows (60 s) after which the pack's own reference resistance is frozen

FEATURE_NAMES = [
    "v_cell_mean", "v_cell_min", "i_pack_mean", "i_pack_std", "r_pack_mohm", "v_cell_comp", "v_dip_cnt",
    "ia_mean", "ib_mean", "ia_std", "ib_std", "ia_hf", "ib_hf", "ia_lfo", "ib_lfo", "ab_imb",
    "ia_resid", "ib_resid", "cmd_a", "cmd_b", "cmd_mean",
    "i_fc_mean", "v_fc_mean", "v_fc_rip", "i_tel_mean", "i_tel_max", "i_cam_mean", "v_cam_err",
    "t_board", "ipack_resid", "p_cam_mean", "r_drift_mohm",
]
N_FEAT = len(FEATURE_NAMES)

# feature groups, used to explain an alarm ("which part of the system looks wrong")
GROUPS = {
    "battery": ["v_cell_mean", "v_cell_min", "r_pack_mohm", "v_cell_comp", "v_dip_cnt", "r_drift_mohm"],
    "pack current": ["i_pack_mean", "i_pack_std", "ipack_resid"],
    "ESC A": ["ia_mean", "ia_std", "ia_hf", "ia_lfo", "ia_resid"],
    "ESC B": ["ib_mean", "ib_std", "ib_hf", "ib_lfo", "ib_resid"],
    "ESC balance": ["ab_imb"],
    "FC rail": ["i_fc_mean", "v_fc_mean", "v_fc_rip"],
    "telemetry rail": ["i_tel_mean", "i_tel_max"],
    "camera rail": ["i_cam_mean", "v_cam_err", "p_cam_mean"],
    "board": ["t_board"],
    "context": ["cmd_a", "cmd_b", "cmd_mean"],
}


CMD_PER_WIN = 5    # flight-controller commands arrive at 50 Hz -> 5 per window


def _win(x, w=WIN):
    n = (len(x) // w) * w
    return np.asarray(x[:n], dtype=np.float64).reshape(-1, w)


def _cwin(x, nw):
    return _win(x, CMD_PER_WIN)[:nw].mean(1)


def _lagmix(p):
    """window-mean command power, mixed with the previous window to match the motor lag"""
    q = p.copy()
    q[1:] = LAG_MIX * p[1:] + (1 - LAG_MIX) * p[:-1]
    return q


def calibrate(flights):
    """Fit the command->current models on NOMINAL flights (stored in deploy params).
    i_branch ~ k_esc * <cmd^1.5> / v_pack ;  i_pack ~ (k_pack * <mean_motors cmd^1.5> + k_av) / v_pack
    (<.> = window mean, lag-mixed with the previous window)"""
    xa, ya, xp, yp = [], [], [], []
    for d in flights:
        v = _win(d["v_pack"]).mean(1)
        nw = len(v)
        for c, i in (("cmd_a", "i_esc_a"), ("cmd_b", "i_esc_b")):
            pa = _lagmix(_cwin(np.asarray(d[c], np.float64) ** 1.5, nw))
            xa.append(pa / v); ya.append(_win(d[i]).mean(1))
        pp = _lagmix(_cwin(d["cmd_p15"], nw))
        xp.append(np.c_[pp / v, 1.0 / v]); yp.append(_win(d["i_pack"]).mean(1))
    xa, ya = np.concatenate(xa), np.concatenate(ya)
    k_esc = float((xa @ ya) / (xa @ xa))
    xp, yp = np.vstack(xp), np.concatenate(yp)
    k_pack, k_av = np.linalg.lstsq(xp, yp, rcond=None)[0]
    return dict(k_esc=k_esc, k_pack=float(k_pack), k_av=float(k_av))


def extract(d, cal, return_aux=False):
    """Raw flight dict -> (X [n_win, N_FEAT] float32, y [n_win] window labels, armed [n_win])."""
    nc = d["n_cells"]
    V = _win(d["v_pack"]); I = _win(d["i_pack"])
    A = _win(d["i_esc_a"]); B = _win(d["i_esc_b"])
    vm = V.mean(1); im = I.mean(1)
    nw = len(vm)

    # internal resistance from window-to-window steps (slow EMA, carried across windows)
    ca = _cwin(d["cmd_a"], nw); cb = _cwin(d["cmd_b"], nw); cm = _cwin(d["cmd_mean"], nw)
    armed = (cm > 0.01).astype(np.int8)
    r = np.empty(nw); r_e = 0.0
    rd = np.zeros(nw); r_ref = None; n_arm = 0
    for k in range(nw):
        if k > 0:
            di = im[k] - im[k - 1]
            if abs(di) > DI_MIN:
                ri = -(vm[k] - vm[k - 1]) / di
                ri = min(max(ri, 0.0), 0.5)
                r_e = ri if r_e == 0.0 else (1 - R_ALPHA) * r_e + R_ALPHA * ri
        r[k] = r_e
        n_arm += int(armed[k])
        if r_ref is None and n_arm >= R_REF_WIN:
            r_ref = r_e
        rd[k] = 0.0 if r_ref is None else r_e - r_ref

    dips = (V < (vm * (1 - DIP_FRAC))[:, None]).sum(1)

    def hf(X):
        return np.sqrt((np.diff(X, axis=1) ** 2).mean(1))

    def lfo(X):
        sub = X.reshape(X.shape[0], WIN // SUB, SUB).mean(2)
        return sub.std(1)

    pa = _lagmix(_cwin(np.asarray(d["cmd_a"], np.float64) ** 1.5, nw))
    pb = _lagmix(_cwin(np.asarray(d["cmd_b"], np.float64) ** 1.5, nw))
    pp = _lagmix(_cwin(d["cmd_p15"], nw))
    am = A.mean(1); bm = B.mean(1)
    vsafe = np.maximum(vm, 1.0)
    F = np.empty((nw, N_FEAT))
    F[:, 0] = vm / nc
    F[:, 1] = V.min(1) / nc
    F[:, 2] = im
    F[:, 3] = I.std(1)
    F[:, 4] = r * 1000.0
    F[:, 5] = (vm + im * r) / nc
    F[:, 6] = dips
    F[:, 7] = am; F[:, 8] = bm
    F[:, 9] = A.std(1); F[:, 10] = B.std(1)
    F[:, 11] = hf(A); F[:, 12] = hf(B)
    F[:, 13] = lfo(A); F[:, 14] = lfo(B)
    F[:, 15] = (am - bm) / (am + bm + 1.0)
    F[:, 16] = am - cal["k_esc"] * pa / vsafe
    F[:, 17] = bm - cal["k_esc"] * pb / vsafe
    F[:, 18] = ca; F[:, 19] = cb; F[:, 20] = cm
    F[:, 21] = _win(d["i_fc"]).mean(1)
    VF = _win(d["v_fc"])
    F[:, 22] = VF.mean(1); F[:, 23] = VF.std(1)
    T = _win(d["i_tel"])
    F[:, 24] = T.mean(1); F[:, 25] = T.max(1)
    F[:, 26] = _win(d["i_cam"]).mean(1)
    F[:, 27] = _win(d["v_cam"]).mean(1) - d["cam_sp"]
    F[:, 28] = _win(d["t_board"]).mean(1)
    F[:, 29] = im - (cal["k_pack"] * pp + cal["k_av"]) / vsafe
    F[:, 30] = (_win(d["i_cam"]) * _win(d["v_cam"])).mean(1)
    F[:, 31] = rd * 1000.0

    y = (_win(d["label"]).mean(1) > 0.5).astype(np.int8)
    out = (F.astype(np.float32), y, armed)
    if return_aux:
        return out + (dict(r=r, vm=vm, im=im),)
    return out
