"""Download the public datasets the project uses for pre-training and sanity checks.

Run this on your own computer (the build server cannot reach KiltHub/figshare):
    python tools/download_public.py --list
    python tools/download_public.py evtol m100           # small/medium sets first
    python tools/download_public.py alfa --max-gb 5

KiltHub (Carnegie Mellon) is a figshare instance, so the public figshare API lists every file
of an article with its size and direct download link. RflyMAD is hosted on Kaggle / Beihang
cloud and has to be fetched by hand (instructions printed).
"""
import argparse, json, os, sys, urllib.request

API = "https://api.figshare.com/v2/articles/{}"
SETS = {
    "evtol": dict(article=14226830, what="eVTOL battery dataset (Bills et al., Sci. Data 2023): 22 cells, "
                  "takeoff/cruise/landing duty cycles. Use for the battery model, R_int and SoC estimator checks."),
    "m100": dict(article=12683453, search="Data Collected with Package Delivery Quadcopter Drone", what="DJI Matrice 100 in-flight energy dataset (Rodrigues et al., Sci. Data 2021): "
                 "209 flights, battery V/I + wind + IMU. Use for the pack-current model and nominal-flight statistics."),
    "vtol": dict(article=21997787, what="Package-delivery VTOL drone energy data (CMU AirLab, 2023). Optional, "
                 "second platform for portability checks."),
    "alfa": dict(article=12707963, what="ALFA fault dataset (Keipour et al., IJRR 2021): fixed-wing, actuator/engine "
                 "faults. No power-rail data; use only for evaluation-protocol ideas (onset labels, delay metrics)."),
}
MANUAL = {
    "rflymad": "RflyMAD (Le et al., IJRR 2025): 5629 multicopter cases, 11 fault types incl. motor/propeller, "
               "battery, sensors; SIL, HIL and real flight. Download page: "
               "https://rfly-openha.github.io/documents/4_resources/dataset.html (Kaggle or Beihang Yunpan). "
               "Start with the real-flight motor and battery cases only (the full set is ~114 GB).",
}


def files_of(article, search=None):
    """Files of a figshare/KiltHub article. If the id does not answer (ids are copied from the
    landing pages; the M100 one is not double-checked), fall back to a title search."""
    try:
        with urllib.request.urlopen(API.format(article), timeout=60) as r:
            meta = json.load(r)
        return meta.get("title", ""), meta.get("files", [])
    except Exception as e:
        if not search:
            raise
        print(f"  article {article} failed ({e}); searching figshare for: {search}")
        req = urllib.request.Request("https://api.figshare.com/v2/articles/search", method="POST",
                                     data=json.dumps({"search_for": search}).encode(),
                                     headers={"Content-Type": "application/json"})
        hits = json.load(urllib.request.urlopen(req, timeout=60))
        for h in hits[:5]:
            print(f"   candidate {h['id']}: {h['title']}")
        if not hits:
            raise SystemExit("no match; open the paper's data-availability link and pass the id by hand")
        return files_of(hits[0]["id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out", default="data_public")
    ap.add_argument("--max-gb", type=float, default=2.0, help="skip single files larger than this")
    a = ap.parse_args()
    if a.list or not a.names:
        for k, v in {**SETS, **{k: dict(what=w) for k, w in MANUAL.items()}}.items():
            print(f"{k:8s} {v['what']}")
        return
    for name in a.names:
        if name in MANUAL:
            print("MANUAL:", MANUAL[name]); continue
        title, files = files_of(SETS[name]["article"], SETS[name].get("search"))
        d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
        print(f"== {name}: {title} ({len(files)} files)")
        for f in files:
            gb = f["size"] / 1e9
            dst = os.path.join(d, f["name"])
            if gb > a.max_gb:
                print(f"  skip {f['name']} ({gb:.1f} GB > --max-gb)"); continue
            if os.path.exists(dst) and os.path.getsize(dst) == f["size"]:
                print(f"  have {f['name']}"); continue
            print(f"  get  {f['name']} ({gb * 1000:.0f} MB)")
            urllib.request.urlretrieve(f["download_url"], dst)
        json.dump(files, open(os.path.join(d, "_files.json"), "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
