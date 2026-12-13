"""The error-analysis selection matches the saved held-out records it is built from."""
import json
from pathlib import Path

from scripts.error_analysis import problems

OUT = Path(__file__).resolve().parents[1] / "out" / "analysis"


def test_problem_flights_match_the_held_out_summaries():
    tags = []
    for s in "ABC":
        recs = json.loads((OUT / f"holdout_v1_3_2_set{s}.json").read_text())["flights"]
        tags += [problems(r) for r in recs]
    flat = [t for ts in tags for t in ts]
    assert sum(bool(t) for t in tags) == 21
    assert flat.count("missed") == 1 and flat.count("after touchdown") == 12
    assert flat.count("false alarm") == 4 and flat.count("before onset") == 1
    assert sum(t.startswith("source") for t in flat) == 5


def test_page_template_has_the_data_slot():
    page = (Path(__file__).resolve().parents[1] / "scripts" / "error_analysis_page.html").read_text(encoding="utf-8")
    assert page.count("/*DATA*/null") == 1
