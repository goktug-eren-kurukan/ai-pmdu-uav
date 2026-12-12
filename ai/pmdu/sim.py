"""
pmdu.sim — Virtual vehicle v2 for the AI-assisted PMDU.

Matches the Conceptual Design Report (CDR) architecture:
  * battery 3S-6S LiPo (preset 's1000_6s' = DJI S1000-class octocopter, 'quad_4s' = small quad)
  * PMDU input shunt sees the whole pack current (propulsion bus is measured, never cut)
  * two ESC branches are measured individually (motor A and the diagonal motor B, same spin)
  * three avionics outputs: flight controller 5.2 V, telemetry radio 5.2 V,
    camera rail set by the MCU to 6.5 / 9 / 11.5 V (buck-boost)
  * context from the flight controller: per-motor commands at 50 Hz

Sampling rate FS = 5 kHz (CDR ER-2: branch currents sampled at >= 5 kHz).

Everything here is a MODEL. Numbers come from the reference parts in the CDR
(S1000 spec: 500 W max per motor, 1500 W hover at 9.5 kg; Cube Orange 2.5 A max;
RFD868x 1 A TX peak; Sony FCB-EV7520A 3.2 W / 4.0 W) and from typical LiPo data.
They must be re-calibrated with bench measurements before any claim is made.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.signal import lfilter

FS = 5000            # Hz, raw sampling rate
CMD_RATE = 50        # Hz, motor command updates from the flight controller

FAULT_TYPES = [
    "cell_resistance_rise",   # ageing / weak cell: series resistance grows
    "esc_oscillation",        # growing current oscillation on one ESC branch (desync, loose mount)
    "esc_friction",           # one motor draws more current for the same command (bearing, damaged prop)
    "payload_overcurrent",    # camera/payload rail current creeps up
    "rail_degradation",       # 5.2 V FC rail: ripple grows and voltage droops (failing capacitor/regulator)
    "connector_intermittent", # loose battery connector: short voltage dips
    "sensor_drift",           # pack current sensor offset drifts
]

# typical LiPo cell open-circuit voltage vs state of charge
SOC_PTS = np.array([0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00])
OCV_PTS = np.array([3.27, 3.50, 3.60, 3.68, 3.72, 3.76, 3.80, 3.85, 3.92, 4.00, 4.08, 4.20])


def ocv_cell(soc):
    return np.interp(np.clip(soc, 0, 1), SOC_PTS, OCV_PTS)


def soc_from_ocv(v_cell):
    return np.interp(v_cell, OCV_PTS, SOC_PTS)


@dataclass
class Preset:
    name: str
    n_cells: int
    cap_ah: tuple          # (min, max) pack capacity
    n_motors: int
    p_motor_max: float     # W electrical per motor at full command
    p_hover_ref: float     # W total hover power at m_ref
    m_ref: float           # kg
    mass: tuple            # (min, max) take-off mass, kg
    kv: float
    r0_cell_ref: float     # ohm per cell at cap_ref
    cap_ref: float


PRESETS = {
    # DJI S1000: 6S 10-20 Ah, 6-11 kg, 500 W max per motor, 1500 W hover @ 9.5 kg, KV 400
    "s1000_6s": Preset("s1000_6s", 6, (12.0, 20.0), 8, 500.0, 1500.0, 9.5, (7.0, 10.5), 400.0, 0.0022, 16.0),
    # generic 4S quad for portability tests
    "quad_4s": Preset("quad_4s", 4, (4.0, 6.0), 4, 220.0, 300.0, 2.0, (1.6, 2.4), 920.0, 0.0050, 5.0),
}

# avionics loads (reference parts in the CDR)
FC_RAIL_V = 5.2
CAM_SETPOINTS = (6.5, 9.0, 11.5)


@dataclass
class FlightConfig:
    preset: str = "s1000_6s"
    duration_s: float = 360.0
    seed: int = 0
    fault: str | None = None
    fault_onset_s: float | None = None
    fault_ramp_s: float | None = None
    severity: float | None = None
    cam_setpoint: float | None = None
    cap_ah: float | None = None        # override pack capacity (Ah)
    soc0: float | None = None          # override initial state of charge
    rest_s: float = 0.0                # extra time on the ground after landing (motors off, avionics on)
    # Solve the battery current/voltage loop until the current that drains the SoC is the same current that is
    # measured. The frozen anomaly dataset (v1) used two fixed-point passes, which leaves the SoC integrated from
    # a current 0.3-1.6 % lower than the reported pack current; harmless for the anomaly features, but it biases
    # any coulomb-counting check. Default stays False so the v1 dataset and results reproduce bit for bit.
    converge_battery: bool = False
    meta: dict = field(default_factory=dict)


def _lp_noise(rng, n, fc_hz, std, fs):
    a = np.exp(-2 * np.pi * fc_hz / fs)
    y = lfilter([1 - a], [1, -a], rng.normal(0, 1, n))
    return y / (y.std() + 1e-12) * std


def _mission(rng, n_cmd, dur, hover_u, land_ref=None):
    """Collective command (0..1) and attitude demands at CMD_RATE: idle, take-off, segments, landing."""
    t = np.arange(n_cmd) / CMD_RATE
    u = np.zeros(n_cmd)
    roll = np.zeros(n_cmd)
    pitch = np.zeros(n_cmd)
    yaw = np.zeros(n_cmd)
    arm_t = rng.uniform(2, 5)
    to0, to1 = arm_t + 2, arm_t + 8
    land_ref = dur if land_ref is None else land_ref           # landing is timed from the end of the flight part
    land0, land1 = land_ref - 25, land_ref - 10
    u[(t >= arm_t)] = 0.08                                     # armed idle
    m = (t >= to0) & (t < to1)
    u[m] = 0.08 + (hover_u * 1.15 - 0.08) * (t[m] - to0) / (to1 - to0)
    fly = (t >= to1) & (t < land0)
    u[fly] = hover_u
    m = (t >= land0) & (t < land1)
    u[m] = hover_u - (hover_u - 0.15) * (t[m] - land0) / (land1 - land0)
    u[t >= land1] = 0.0                                        # disarmed

    # mission segments: cruise (pitch + more collective), climbs, yaw turns, aggressive manoeuvres
    seg_t = to1 + 3
    while seg_t < land0 - 15:
        kind = rng.choice(["hover", "cruise", "climb", "descent", "yaw", "aggressive"], p=[.25, .3, .12, .1, .13, .1])
        d = rng.uniform(8, 35)
        s = (t >= seg_t) & (t < min(seg_t + d, land0 - 5))
        ramp = np.clip(np.minimum(t - seg_t, seg_t + d - t) / 2.5, 0, 1)
        if kind == "cruise":
            sp = rng.uniform(0.3, 1.0)
            pitch += np.where(s, sp * 0.06 * ramp, 0)
            u += np.where(s, sp * 0.10 * hover_u * ramp, 0)
        elif kind == "climb":
            u += np.where(s, rng.uniform(0.10, 0.22) * hover_u * ramp, 0)
        elif kind == "descent":
            u -= np.where(s, rng.uniform(0.08, 0.18) * hover_u * ramp, 0)
        elif kind == "yaw":
            yaw += np.where(s, rng.choice([-1, 1]) * rng.uniform(0.02, 0.06) * ramp, 0)
        elif kind == "aggressive":
            roll += np.where(s, 0.05 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t) * ramp, 0)
            pitch += np.where(s, 0.05 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t + 1) * ramp, 0)
            u += np.where(s, rng.uniform(0.05, 0.15) * hover_u * ramp, 0)
        seg_t += d + rng.uniform(0, 5)
    return t, u, roll, pitch, yaw, fly, arm_t, land1


def simulate_flight(cfg: FlightConfig, return_raw=True) -> dict:
    P = PRESETS[cfg.preset]
    rng = np.random.default_rng(cfg.seed)
    dur = cfg.duration_s
    n = int(dur * FS)
    t = np.arange(n) / FS

    # ---------- flight-to-flight variability (all NORMAL) ----------
    cap = cfg.cap_ah if cfg.cap_ah else rng.uniform(*P.cap_ah)
    mass = rng.uniform(*P.mass)
    soc0 = cfg.soc0 if cfg.soc0 is not None else rng.uniform(0.80, 1.00)
    t_amb = rng.uniform(0, 40)                      # deg C
    age = rng.uniform(0.85, 1.30)                   # normal spread of healthy packs
    r0 = P.r0_cell_ref * (P.cap_ref / cap) * age * (1 + 0.012 * (25 - t_amb))
    tau1 = rng.uniform(15, 35)                      # s, RC branch
    r1 = 0.6 * r0
    wind = rng.uniform(0.2, 1.0)                    # turbulence level
    eff = 1 + rng.normal(0, 0.025, P.n_motors)      # motor/ESC spread
    cam_sp = cfg.cam_setpoint if cfg.cam_setpoint else float(rng.choice(CAM_SETPOINTS))

    p_hover = P.p_hover_ref * (mass / P.m_ref) ** 1.5
    hover_u = (p_hover / P.n_motors / P.p_motor_max) ** (2 / 3)

    # ---------- commands at 50 Hz -> mixer ----------
    n_cmd = int(dur * CMD_RATE)
    tc, u, roll, pitch, yaw, fly_c, arm_t, land_t = _mission(rng, n_cmd, dur, hover_u, land_ref=dur - cfg.rest_s)
    turb = lambda fc, s: _lp_noise(rng, n_cmd, fc, s, CMD_RATE)
    roll = roll + np.where(fly_c, turb(1.5, 0.012 * wind), 0)
    pitch = pitch + np.where(fly_c, turb(1.5, 0.012 * wind), 0)
    yaw = yaw + np.where(fly_c, turb(0.8, 0.006 * wind), 0)
    u = u + np.where(fly_c, turb(1.0, 0.02 * wind * hover_u), 0)

    ang = np.deg2rad(45 + 360 / P.n_motors * np.arange(P.n_motors)) if P.n_motors == 4 else \
        np.deg2rad(22.5 + 360 / P.n_motors * np.arange(P.n_motors))
    spin = np.array([1 if k % 2 == 0 else -1 for k in range(P.n_motors)])
    cmd = (u[None, :] + np.sin(ang)[:, None] * roll[None, :] + np.cos(ang)[:, None] * pitch[None, :]
           + spin[:, None] * yaw[None, :])
    cmd = np.clip(cmd, 0, 1) * (u[None, :] > 0)
    a_idx, b_idx = 0, P.n_motors // 2                 # monitored pair: diagonal, same spin

    # ---------- fault set-up ----------
    fault = cfg.fault
    sev = cfg.severity if cfg.severity is not None else rng.uniform(0.6, 1.4)
    onset = cfg.fault_onset_s if cfg.fault_onset_s is not None else rng.uniform(70, 160)
    ramp_s = cfg.fault_ramp_s if cfg.fault_ramp_s is not None else rng.uniform(40, 110)
    br = int(rng.integers(0, 2))                     # which monitored branch (0 = A, 1 = B)
    prog = np.zeros(n) if fault is None else np.clip((t - onset) / ramp_s, 0, 1)
    prog_c = np.zeros(n_cmd) if fault is None else np.clip((tc - onset) / ramp_s, 0, 1)

    # friction fault: same thrust needs more current; the FC also raises that motor a little
    if fault == "esc_friction":
        k = a_idx if br == 0 else b_idx
        cmd[k] = np.clip(cmd[k] * (1 + 0.06 * sev * prog_c), 0, 1)

    # upsample commands (zero-order hold) and motor lag (~60 ms)
    idx = np.minimum((t * CMD_RATE).astype(int), n_cmd - 1)
    alag = np.exp(-1 / (FS * 0.06))
    n_m = P.n_motors

    # bus voltage is needed for current; iterate once with nominal voltage, then correct
    v_nom = 3.8 * P.n_cells
    i_mot = np.zeros((n_m, n))
    for k in range(n_m):
        c = lfilter([1 - alag], [1, -alag], cmd[k, idx])
        p = P.p_motor_max * np.clip(c, 0, 1) ** 1.5 * eff[k]
        i_mot[k] = p / v_nom
    # blade-pass ripple on the two monitored branches (2 blades)
    for k in (a_idx, b_idx):
        f_bp = 2 * P.kv * v_nom * np.clip(cmd[k, idx], 0, 1) / 60.0
        ph = 2 * np.pi * np.cumsum(f_bp) / FS + rng.uniform(0, 6.28)
        i_mot[k] *= 1 + 0.03 * np.sin(ph) + 0.01 * np.sin(2 * ph)

    kf = a_idx if br == 0 else b_idx
    if fault == "esc_friction":
        i_mot[kf] *= 1 + 0.30 * sev * prog
    if fault == "esc_oscillation":
        f_osc = rng.uniform(8, 40)
        i_mot[kf] *= 1 + 0.28 * sev * prog * np.sin(2 * np.pi * f_osc * t + rng.uniform(0, 6.28))
    i_mot = np.clip(i_mot, 0, None)

    # ---------- avionics (load side) ----------
    armed = t >= arm_t
    i_fc = 0.55 + 0.15 * armed + _lp_noise(rng, n, 2.0, 0.03, FS)          # Cube + GPS + RX, ~0.6-0.8 A
    # telemetry radio: TX bursts (TDM), 1 A peak at full power, ~25% duty
    burst = ((t * 25.0) % 1.0) < rng.uniform(0.15, 0.30)
    tx_pk = rng.uniform(0.55, 0.95)
    i_tel = 0.08 + tx_pk * burst
    # camera: 3.2 W normal, 4.0 W while zoom/focus moves
    zoom = np.zeros(n, bool)
    for _ in range(rng.integers(2, 6)):
        s0 = rng.uniform(10, dur - 20)
        zoom |= (t >= s0) & (t < s0 + rng.uniform(1, 6))
    p_cam = np.where(zoom, 4.0, 3.2) * (t >= arm_t - 2)
    if fault == "payload_overcurrent":
        p_cam = p_cam + 6.0 * sev * prog                                     # creeping fault current
    i_cam = p_cam / cam_sp + _lp_noise(rng, n, 20, 0.004, FS)

    v_fc = FC_RAIL_V - 0.02 * i_fc + _lp_noise(rng, n, 500, 0.004, FS)
    if fault == "rail_degradation":
        rip_f = rng.uniform(80, 400)
        v_fc = v_fc - 0.18 * sev * prog + 0.12 * sev * prog * np.sin(2 * np.pi * rip_f * t)
    v_cam = cam_sp - 0.03 * i_cam + _lp_noise(rng, n, 500, 0.006, FS)

    # input-side current of the avionics converters (efficiency ~88%) and PMDU self-consumption
    eta = 0.88
    p_av = (v_fc * i_fc + FC_RAIL_V * i_tel + v_cam * i_cam) / eta + 0.9

    # ---------- battery (Thevenin) ----------
    r0_mult = np.ones(n)
    if fault == "cell_resistance_rise":
        r0_mult = 1 + 2.2 * sev * prog
    i_prop = i_mot.sum(0)
    # one fixed-point correction: currents scale with 1/V
    i_tot = i_prop + p_av / v_nom
    for it in range(30 if cfg.converge_battery else 2):
        i_used = i_tot
        soc = soc0 - np.cumsum(i_tot) / FS / 3600.0 / cap
        ocv = P.n_cells * ocv_cell(soc)
        a1 = np.exp(-1 / (FS * tau1))
        v1 = lfilter([r1 * (1 - a1)], [1, -a1], i_tot) * P.n_cells
        v_pack = ocv - i_tot * r0 * P.n_cells * r0_mult - v1
        scale = v_nom / np.maximum(v_pack, 2.8 * P.n_cells)
        i_tot = i_prop * scale + p_av / np.maximum(v_pack, 2.8 * P.n_cells)
        if cfg.converge_battery and np.max(np.abs(i_tot - i_used)) < 1e-4:
            break
    if cfg.converge_battery:            # final pass with the converged current, so soc, v_pack and i_tot agree
        soc = soc0 - np.cumsum(i_tot) / FS / 3600.0 / cap
        ocv = P.n_cells * ocv_cell(soc)
        v1 = lfilter([r1 * (1 - a1)], [1, -a1], i_tot) * P.n_cells
        v_pack = ocv - i_tot * r0 * P.n_cells * r0_mult - v1
        scale = v_nom / np.maximum(v_pack, 2.8 * P.n_cells)
    i_mot = i_mot * scale[None, :]

    if fault == "connector_intermittent":
        rate = (0.3 + 8.0 * sev * prog)                                      # dips per second
        ev = np.flatnonzero((rng.random(n) < rate / FS) & (prog > 0))
        dip = np.zeros(n)
        if ev.size:
            w = rng.integers(10, 80, ev.size)                                # 2-16 ms
            depth = rng.uniform(0.05, 0.20, ev.size)                         # extra ohms
            for e, ww, dd in zip(ev, w, depth):
                dip[e:e + ww] = np.maximum(dip[e:e + ww], dd)
        v_pack = v_pack - i_tot * dip

    # ---------- board temperature ----------
    at = np.exp(-1 / (FS * 90))
    t_board = t_amb + 4 + lfilter([1 - at], [1, -at], 0.0025 * i_tot ** 2 + 0.6 * p_av / 10)

    # ---------- sensors (ADC models) ----------
    def adc(x, lsb, noise):
        y = x + rng.normal(0, noise, x.shape)
        return np.round(y / lsb) * lsb
    m_vpack = adc(v_pack, 0.0002, 0.004)               # 20-bit monitor class
    m_ipack = adc(i_tot + rng.normal(0, 0.05) , 0.002, 0.06)
    if fault == "sensor_drift":
        m_ipack = m_ipack + 4.0 * sev * prog
    m_ia = adc(i_mot[a_idx] + rng.normal(0, 0.03), 0.0122, 0.05)   # 12-bit ADC over 50 A
    m_ib = adc(i_mot[b_idx] + rng.normal(0, 0.03), 0.0122, 0.05)
    m_ifc = adc(i_fc, 0.001, 0.005)
    m_vfc = adc(v_fc, 0.001, 0.003)
    m_itel = adc(i_tel, 0.001, 0.005)
    m_icam = adc(i_cam, 0.001, 0.004)
    m_vcam = adc(v_cam, 0.002, 0.004)
    m_tb = adc(t_board, 0.0625, 0.05)

    label = (prog > 0).astype(np.int8)
    out = dict(
        fs=FS, n_cells=P.n_cells, cap_ah=cap, cam_sp=cam_sp,
        v_pack=m_vpack.astype(np.float32), i_pack=m_ipack.astype(np.float32),
        i_esc_a=m_ia.astype(np.float32), i_esc_b=m_ib.astype(np.float32),
        i_fc=m_ifc.astype(np.float32), v_fc=m_vfc.astype(np.float32),
        i_tel=m_itel.astype(np.float32), i_cam=m_icam.astype(np.float32), v_cam=m_vcam.astype(np.float32),
        t_board=m_tb.astype(np.float32),
        cmd_a=cmd[a_idx].astype(np.float32), cmd_b=cmd[b_idx].astype(np.float32),
        cmd_mean=cmd.mean(0).astype(np.float32), cmd_p15=(cmd ** 1.5).mean(0).astype(np.float32),
        armed_c=(u > 0).astype(np.int8),
        label=label,
        truth=dict(soc=soc.astype(np.float32), i_tot=i_tot.astype(np.float32),
                   r0_pack=(r0 * P.n_cells * r0_mult).astype(np.float32)),
        meta=dict(preset=P.name, fault=fault, onset_s=onset if fault else None,
                  ramp_s=ramp_s if fault else None, severity=sev if fault else None,
                  branch=("A" if br == 0 else "B") if fault in ("esc_friction", "esc_oscillation") else None,
                  soc0=soc0, cap_ah=cap, mass_kg=mass, t_amb=t_amb, r0_cell=r0, wind=wind,
                  cam_sp=cam_sp, arm_t=arm_t, land_t=land_t, seed=cfg.seed, duration_s=dur),
    )
    return out


if __name__ == "__main__":
    import time
    t0 = time.time()
    d = simulate_flight(FlightConfig(seed=3))
    print("sim time %.2fs" % (time.time() - t0), d["meta"])
    for k in ("v_pack", "i_pack", "i_esc_a", "i_esc_b", "i_fc", "v_fc", "i_tel", "i_cam", "v_cam", "t_board"):
        x = d[k]
        print(f"{k:8s} min={x.min():8.3f} mean={x.mean():8.3f} max={x.max():8.3f}")
    print("min SoC", d["truth"]["soc"].min())
