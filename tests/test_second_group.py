"""The second group must be scored fairly, and the pages must match the results file."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import second_group as sg  # noqa: E402


def test_the_file_holds_what_the_page_says_and_no_names():
    M = sg.milan()
    assert (M.group == "healthy").sum() == 210 and (M.group == "dementia").sum() == 12
    assert set(M.columns) == {"group", "sex", "age", "education", *sg.SHARED}
    assert (M[sg.SHARED] > 0).all().all()


def test_the_results_file_is_current_and_the_pages_match_it():
    saved = json.loads((ROOT / "results" / "second_group.json").read_text())
    now = sg.run()
    assert now["people"] == saved["people"]
    a, b = saved["trained_on_DARWIN"]["time and pressure"], now["trained_on_DARWIN"]["time and pressure"]
    assert a["flagged"] == b["flagged"]
    assert abs(a["auc_dementia_vs_healthy_80_plus"] - b["auc_dementia_vs_healthy_80_plus"]) < 0.01
    for page in ("README.md", "LOOKALIKES.md"):
        text = (ROOT / page).read_text()
        assert f"{a['auc_dementia_vs_healthy_80_plus']:.2f}" in text
        n, of = a["flagged"]["healthy 80 and over"]
        assert f"{n} of the {of}" in text
