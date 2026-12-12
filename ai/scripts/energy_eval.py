"""ER-7 check on long simulated discharges: SoC error and remaining-time error at 20 % SoC.

python -m scripts.energy_eval  -> out/energy_results.json, out/fig_energy.png
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pmdu.sim import simulate_flight, FlightConfig
from pmdu.features import extract
from pmdu.energy import EnergyEstimator, WIN_S
from pmdu.sim import soc_from_ocv, ocv_cell

OUT = os.path.join(ROOT, "out")


def learned_capacity(d, cap_nominal, rng, noise_v=0.005):
    """Capacity learned from the previous flight: Ah used / (SoC before - SoC after), both SoC values
    from rested OCV readings with +-5 mV per-cell measurement noise (one flight, cut before 15 % SoC)."""
    soc, i = d["truth"]["soc"], d["truth"]["i_tot"]
    k = np.flatnonzero(soc < 0.15)
    k = k[0] if k.size else len(soc) - 1
    ah = i[:k].sum() / 5000 / 3600
    s0 = soc_from_ocv(ocv_cell(soc[0]) + rng.normal(0, noise_v))
    s1 = soc_from_ocv(ocv_cell(soc[k]) + rng.normal(0, noise_v))
    return float(ah / (s0 - s1))


def run_one(seed, cap_err, gain, learn=False):
    cfg = FlightConfig(seed=seed, duration_s=900, cap_ah=12.0, soc0=1.0)
    d = simulate_flight(cfg)
    cal = json.load(open(os.path.join(OUT, "calibration.json")))["s1000_6s"]
    X, y, armed, aux = extract(d, cal, return_aux=True)
    soc_true = d["truth"]["soc"][::500][:len(y)]
    i_true = d["truth"]["i_tot"][:len(y) * 500].reshape(-1, 500).mean(1)
    cap_conf = 12.0 * cap_err
    if learn:   # previous flight on the same pack (different seed) teaches the capacity
        rng = np.random.default_rng(seed)
        caps = [learned_capacity(simulate_flight(FlightConfig(seed=seed + 100 * j, duration_s=900, cap_ah=12.0,
                                                               soc0=1.0)), cap_conf, rng) for j in range(1, 1 + learn)]
        cap_conf = float(np.mean(caps))
    est = EnergyEstimator(d["n_cells"], cap_conf_ah=cap_conf, gain=gain)
    soc_e, t_e = np.zeros(len(y)), np.zeros(len(y))
    for k in range(len(y)):
        soc_e[k], t_e[k] = est.step(aux["vm"][k], aux["im"][k], aux["r"][k], armed[k])
    # ground truth remaining time to 10 % SoC, from the true future
    flying = (armed == 1) & (soc_true >= 0.10)     # scored only above the reserve
    k20 = np.flatnonzero((soc_true <= 0.20) & (armed == 1))
    k10 = np.flatnonzero((soc_true <= 0.10) & (armed == 1))
    out = dict(seed=seed, cap_err=cap_err, gain=gain, learn=learn, cap_conf=cap_conf,
               soc_err_max=float(np.abs(soc_e - soc_true)[flying].max()),
               soc_err_mean=float(np.abs(soc_e - soc_true)[flying].mean()))
    if k20.size and k10.size:
        t_true = (k10[0] - k20[0]) * WIN_S
        out.update(t_true_s=t_true, t_est_s=float(t_e[k20[0]]), t_err_rel=float(abs(t_e[k20[0]] - t_true) / t_true))
    return out, (soc_true, soc_e, t_e, armed)


def main():
    rows, keep = [], None
    cases = [("A: capacity known", 1.0, False), ("B: pack aged 8 %, label capacity used", 1 / 0.92, False),
             ("C: pack aged 8 %, capacity learned from 1 previous flight", 1 / 0.92, 1),
             ("D: pack aged 8 %, capacity averaged over 3 previous flights", 1 / 0.92, 3)]
    traces = {}
    for name, ce, learn in cases:
        for seed in range(6):
            r, tr = run_one(5000 + seed, ce, 0.0, learn)
            r["config"] = name
            rows.append(r)
            if seed == 0:
                traces[name] = tr
            print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "config"})
    summ = {}
    for cfg in sorted(set(r["config"] for r in rows)):
        rr = [r for r in rows if r["config"] == cfg]
        summ[cfg] = dict(soc_err_max=float(np.max([r["soc_err_max"] for r in rr])),
                         t_err_rel_max=float(np.nanmax([r.get("t_err_rel", np.nan) for r in rr])),
                         t_err_rel_mean=float(np.nanmean([r.get("t_err_rel", np.nan) for r in rr])))
    json.dump(dict(rows=rows, summary=summ), open(os.path.join(OUT, "energy_results.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(7, 3.2))
    soc_true = traces[cases[0][0]][0]
    t = np.arange(len(soc_true)) * WIN_S / 60
    m = soc_true >= 0.05
    ax.plot(t[m], soc_true[m] * 100, color="k", lw=2, label="true SoC")
    for (name, _, _), ls in zip(cases, ("-", "--", ":", "-.")):
        ax.plot(t[m], traces[name][1][m] * 100, ls, label=name)
    ax.set_xlabel("time [min]"); ax.set_ylabel("SoC [%]"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("Energy estimator on a simulated S1000 discharge (synthetic)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_energy.png"), dpi=140)


if __name__ == "__main__":
    main()
