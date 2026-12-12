"""ER-7 check on long simulated discharges: SoC error and remaining-time error at 20 % SoC.

python -m scripts.energy_eval  -> out/energy_results.json, out/figures/fig_energy.png

The estimator and the capacity learner see only the board's measured channels (pack voltage, measured pack
current with its offset and noise, armed flag). The simulator's truth is used only to score the result and to
choose the test flights. All flights here use the converged battery solve (FlightConfig.converge_battery), so
the true SoC is drained by exactly the current that the board measures (apart from sensor offset and noise).
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pmdu.sim import simulate_flight, FlightConfig
from pmdu.features import extract
from pmdu.energy import EnergyEstimator, WIN_S, learn_capacity

OUT = os.path.join(ROOT, "out")


LEARN_REST_S = 180.0          # ground rest after landing before the post-flight OCV reading


def learning_flight(seed, rest_s=LEARN_REST_S, lo=0.20, hi=0.40):
    """A previous flight on the same (aged, 12 Ah) pack that lands with reserve and then rests on the ground.

    The flight length is picked so the pack lands at 20-40 % true SoC, the way a pilot would land with
    reserve. This only chooses the test case; the learner itself (pmdu.energy.learn_capacity) sees the
    measured channels and nothing from the simulator's truth.
    """
    fl = 600.0
    for _ in range(6):
        d = simulate_flight(FlightConfig(seed=seed, duration_s=fl + rest_s, cap_ah=12.0, soc0=1.0, rest_s=rest_s,
                                         converge_battery=True))
        s_end = float(d["truth"]["soc"][-1])
        if lo <= s_end <= hi:
            break
        fl = float(round(fl * 0.70 / max(1.0 - s_end, 0.05)))
    return d


def learned_capacity(seed, cal):
    d = learning_flight(seed)
    _, _, armed, aux = extract(d, cal, return_aux=True)
    return learn_capacity(aux["vm"], aux["im"], aux["r"], armed, d["n_cells"])


N_SEEDS = 20
SEED0 = 5000
CASES = [("A: capacity known", 1.0, 0), ("B: pack aged 8 %, label capacity used", 1 / 0.92, 0),
         ("C: pack aged 8 %, capacity learned from 1 previous flight", 1 / 0.92, 1),
         ("D: pack aged 8 %, capacity averaged over 3 previous flights", 1 / 0.92, 3)]
SWEEP = (-0.04, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.04)   # configured-capacity error, for the sensitivity curve


def test_flight(seed):
    """Full discharge on a 12 Ah pack (the scored flight): measured windows plus truth for scoring."""
    cal = json.load(open(os.path.join(OUT, "calibration.json")))["s1000_6s"]
    d = simulate_flight(FlightConfig(seed=seed, duration_s=900, cap_ah=12.0, soc0=1.0, converge_battery=True))
    _, y, armed, aux = extract(d, cal, return_aux=True)
    return dict(seed=seed, n_cells=d["n_cells"], armed=armed, vm=aux["vm"], im=aux["im"], r=aux["r"],
                soc_true=d["truth"]["soc"][::500][:len(y)])


def score(f, cap_conf, gain=0.0):
    est = EnergyEstimator(f["n_cells"], cap_conf_ah=cap_conf, gain=gain)
    n = len(f["armed"])
    soc_e, t_e = np.zeros(n), np.zeros(n)
    for k in range(n):
        soc_e[k], t_e[k] = est.step(f["vm"][k], f["im"][k], f["r"][k], f["armed"][k])
    soc_true, armed = f["soc_true"], f["armed"]
    flying = (armed == 1) & (soc_true >= 0.10)     # scored only above the reserve
    k20 = np.flatnonzero((soc_true <= 0.20) & (armed == 1))
    k10 = np.flatnonzero((soc_true <= 0.10) & (armed == 1))
    out = dict(seed=f["seed"], cap_conf=cap_conf,
               soc_err_max=float(np.abs(soc_e - soc_true)[flying].max()),
               soc_err_mean=float(np.abs(soc_e - soc_true)[flying].mean()))
    if k20.size and k10.size:                      # true remaining time from 20 % to the 10 % reserve
        t_true = (k10[0] - k20[0]) * WIN_S
        t_est = float(t_e[k20[0]])
        out.update(t_true_s=t_true, t_est_s=t_est, t_err_signed=float((t_est - t_true) / t_true),
                   t_err_rel=float(abs(t_est - t_true) / t_true))
    return out, (soc_true, soc_e)


def _learn_job(seed):
    cal = json.load(open(os.path.join(OUT, "calibration.json")))["s1000_6s"]
    return seed, learned_capacity(seed, cal)


def main():
    from multiprocessing import Pool
    seeds = list(range(SEED0, SEED0 + N_SEEDS))
    learn_seeds = [s + 100 * j for s in seeds for j in (1, 2, 3)]
    with Pool(int(os.environ.get("WORKERS", os.cpu_count() or 1))) as pool:
        flights = pool.map(test_flight, seeds)
        caps = dict(pool.map(_learn_job, learn_seeds))
    cap_err = {s: (c / 12.0 - 1.0 if c is not None else None) for s, c in caps.items()}

    rows, traces = [], {}
    for name, ce, learn in CASES:
        for f in flights:
            cap_conf = 12.0 * ce
            if learn:
                cc = [caps[f["seed"] + 100 * j] for j in range(1, 1 + learn) if caps[f["seed"] + 100 * j] is not None]
                cap_conf = float(np.mean(cc)) if cc else cap_conf
            r, tr = score(f, cap_conf)
            r.update(config=name, learn=learn)
            rows.append(r)
            if f["seed"] == SEED0:
                traces[name] = tr
    sweep = []
    for e in SWEEP:
        for f in flights:
            r, _ = score(f, 12.0 * (1 + e))
            sweep.append(dict(cap_err=e, seed=f["seed"], t_err_signed=r.get("t_err_signed"),
                              soc_err_max=r["soc_err_max"]))

    summ = {}
    for name, _, _ in CASES:
        rr = [r for r in rows if r["config"] == name]
        te = np.array([r.get("t_err_rel", np.nan) for r in rr])
        ts = np.array([r.get("t_err_signed", np.nan) for r in rr])
        summ[name] = dict(n=len(rr),
                          soc_err_max=float(np.max([r["soc_err_max"] for r in rr])),
                          soc_within_5pct=int(sum(r["soc_err_max"] <= 0.05 for r in rr)),
                          t_within_10pct=int(np.sum(te <= 0.10)),
                          t_err_rel_median=float(np.nanmedian(te)), t_err_rel_max=float(np.nanmax(te)),
                          t_overestimated=int(np.sum(ts > 0)))
    ce = np.array([v for v in cap_err.values() if v is not None])
    learn_summ = dict(flights=len(cap_err), usable=int(ce.size), rest_s=LEARN_REST_S,
                      err_mean=float(ce.mean()), err_sd=float(ce.std(ddof=1)), err_abs_max=float(np.abs(ce).max()),
                      within_1pct=int(np.sum(np.abs(ce) <= 0.01)))
    sens = {}
    for e in SWEEP:
        ts = np.array([r["t_err_signed"] for r in sweep if r["cap_err"] == e and r["t_err_signed"] is not None])
        sens[f"{e:+.3f}"] = dict(t_err_signed_median=float(np.median(ts)), t_within_10pct=int(np.sum(np.abs(ts) <= 0.10)),
                                 n=int(ts.size))
    json.dump(dict(rows=rows, summary=summ, capacity_learning=learn_summ, learned_capacity_ah=caps,
                   capacity_sensitivity=sens, sweep=sweep), open(os.path.join(OUT, "energy_results.json"), "w"), indent=1)
    print(json.dumps(dict(summary=summ, capacity_learning=learn_summ, capacity_sensitivity=sens), indent=1))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    soc_true = traces[CASES[0][0]][0]
    t = np.arange(len(soc_true)) * WIN_S / 60
    m = soc_true >= 0.05
    ax.plot(t[m], soc_true[m] * 100, color="k", lw=2, label="true SoC")
    for (name, _, _), ls in zip(CASES, ("-", "--", ":", "-.")):
        ax.plot(t[m], traces[name][1][m] * 100, ls, label=name)
    ax.set_xlabel("time [min]"); ax.set_ylabel("SoC [%]"); ax.grid(alpha=.3); ax.legend(fontsize=7)
    ax.set_title(f"Estimator on one simulated discharge (seed {SEED0})", fontsize=9)
    xs = [100 * e for e in SWEEP]
    for f in flights:
        bx.plot(xs, [100 * r["t_err_signed"] for e in SWEEP for r in sweep
                     if r["cap_err"] == e and r["seed"] == f["seed"]], color="0.75", lw=0.8)
    bx.plot(xs, [100 * sens[f"{e:+.3f}"]["t_err_signed_median"] for e in SWEEP], "k-o", ms=3, label="median")
    bx.axhspan(-10, 10, color="tab:green", alpha=0.12, label="ER-7: within 10 %")
    bx.set_xlabel("configured capacity error [%]"); bx.set_ylabel("remaining-time error at 20 % SoC [%]")
    bx.grid(alpha=.3); bx.legend(fontsize=7)
    bx.set_title(f"Sensitivity to capacity error ({N_SEEDS} discharges)", fontsize=9)
    fig.suptitle("Energy estimator, simulated S1000 discharges (synthetic data)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "figures", "fig_energy.png"), dpi=140)


if __name__ == "__main__":
    main()
