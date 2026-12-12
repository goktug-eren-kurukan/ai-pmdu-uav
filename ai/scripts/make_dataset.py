"""Generate the virtual-vehicle dataset and window features.

python -m scripts.make_dataset            (≈15 min on 2 cores)
Outputs out/dataset.npz (features per window + flight index + labels), out/calibration.json and
out/dataset_summary.json (flights, hours and seed ranges per split, generation time).

Since v1.3 the healthy training and threshold-setting (val) sets are much larger. The extra flights use their own
seed ranges and are appended at the end, so every flight of the original plan keeps its seed and the test set
is unchanged.
"""
from __future__ import annotations
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pmdu.sim import simulate_flight, FlightConfig, FAULT_TYPES
from pmdu.features import extract, calibrate, FEATURE_NAMES

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
os.makedirs(OUT, exist_ok=True)


def plan():
    rng = np.random.default_rng(2026)
    jobs = []
    seed = 1000
    def add(split, preset, fault, k):
        nonlocal seed
        for _ in range(k):
            seed += 1
            jobs.append(dict(split=split, preset=preset, fault=fault, seed=seed,
                             duration_s=float(rng.uniform(300, 420))))
    add("train", "s1000_6s", None, 80)
    add("val", "s1000_6s", None, 25)
    add("test", "s1000_6s", None, 30)
    for f in FAULT_TYPES:
        add("test", "s1000_6s", f, 14)
    # portability: a different vehicle class
    add("q_train", "quad_4s", None, 20)
    add("q_val", "quad_4s", None, 8)
    add("q_test", "quad_4s", None, 10)
    for f in FAULT_TYPES:
        add("q_test", "quad_4s", f, 5)
    # v1.3: more healthy flight hours, own seed ranges and random stream (the plan above is untouched)
    rng2 = np.random.default_rng(2027)
    for split, start, k in (("train", 80001, EXTRA_TRAIN), ("val", 81001, EXTRA_VAL)):
        for i in range(k):
            jobs.append(dict(split=split, preset="s1000_6s", fault=None, seed=start + i,
                             duration_s=float(rng2.uniform(300, 420))))
    return jobs


EXTRA_TRAIN = 320     # 80 + 320 = 400 healthy training flights, about 40 h
EXTRA_VAL = 300       # 25 + 300 = 325 healthy threshold-setting flights, about 33 h


CAL = None


def _init(cal):
    global CAL
    CAL = cal


def run(job):
    d = simulate_flight(FlightConfig(preset=job["preset"], seed=job["seed"], fault=job["fault"],
                                     duration_s=job["duration_s"]))
    X, y, armed = extract(d, CAL[job["preset"]])
    keep = None
    if job["split"] == "test" and job["seed"] % 7 == 0:
        keep = {k: d[k][::25].copy() for k in ("v_pack", "i_pack", "i_esc_a", "i_esc_b", "v_fc", "i_cam")}
    return dict(job=job, X=X, y=y, armed=armed, meta=d["meta"], cam_sp=d["cam_sp"], n_cells=d["n_cells"],
                soc=d["truth"]["soc"][::500][:len(y)], keep=keep)


def calib_flights(preset, seeds):
    return [simulate_flight(FlightConfig(preset=preset, seed=s, duration_s=300)) for s in seeds]


if __name__ == "__main__":
    t0 = time.time()
    jobs = plan()
    # calibration from separate nominal flights (seeds disjoint from the dataset)
    cal = {}
    for p, seeds in (("s1000_6s", range(1, 9)), ("quad_4s", range(11, 17))):
        cal[p] = calibrate(calib_flights(p, seeds))
    json.dump(cal, open(os.path.join(OUT, "calibration.json"), "w"), indent=2)
    print("calibration", cal, "%.0fs" % (time.time() - t0))
    with Pool(2, initializer=_init, initargs=(cal,)) as pool:
        res = pool.map(run, jobs, chunksize=4)
    Xs, ys, arm, fid = [], [], [], []
    flights = []
    for k, r in enumerate(res):
        Xs.append(r["X"]); ys.append(r["y"]); arm.append(r["armed"]); fid.append(np.full(len(r["y"]), k))
        m = dict(r["meta"]); m.update(split=r["job"]["split"], n_win=len(r["y"]))
        flights.append(m)
    np.savez_compressed(os.path.join(OUT, "dataset.npz"), X=np.vstack(Xs), y=np.concatenate(ys),
                        armed=np.concatenate(arm), fid=np.concatenate(fid),
                        soc=np.concatenate([r["soc"] for r in res]))
    json.dump(dict(features=FEATURE_NAMES, flights=flights), open(os.path.join(OUT, "flights.json"), "w"),
              indent=1, default=float)
    summary = {}
    for j, m in zip(jobs, flights):
        key = f'{j["split"]} / {j["preset"]} / {"healthy" if j["fault"] is None else "faulty"}'
        s_ = summary.setdefault(key, dict(flights=0, hours=0.0, windows=0, seeds=[j["seed"], j["seed"]]))
        s_["flights"] += 1; s_["windows"] += m["n_win"]; s_["hours"] += m["n_win"] * 0.1 / 3600
        s_["seeds"] = [min(s_["seeds"][0], j["seed"]), max(s_["seeds"][1], j["seed"])]
    for v in summary.values():
        v["hours"] = round(v["hours"], 2)
    json.dump(dict(generated_s=round(time.time() - t0, 1), total_flights=len(jobs), splits=summary),
              open(os.path.join(OUT, "dataset_summary.json"), "w"), indent=1)
    ex = {}
    for k, r in enumerate(res):
        if r["keep"] is not None:
            tag = r["meta"]["fault"] or "nominal"
            if tag not in ex:
                ex[tag] = k
                np.savez_compressed(os.path.join(OUT, f"raw_example_{tag}.npz"), **r["keep"],
                                    onset=r["meta"]["onset_s"] or -1)
    print("flights", len(res), "windows", sum(len(r["y"]) for r in res), "examples", list(ex),
          "%.0fs" % (time.time() - t0))
