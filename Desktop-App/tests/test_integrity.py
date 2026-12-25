"""The app must not show numbers that nobody measured, and must not test on videos it trained on.
Run from the repository root: python -m pytest Desktop-App/tests"""
import ast
import re
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))

from har import config, dataset  # noqa: E402

UCF = [(f"UCF-101/{c}/v_{c}_g{g:02d}_c{k:02d}.avi", y) for y, c in enumerate(("Archery", "Biking", "TaiChi")) for g in range(1, 26) for k in range(1, 5)]


def split(rows, part="val", seed=42):
    paths, labels = map(list, zip(*rows))
    return [[rows[i] for i in idx] for idx in dataset.split_videos(paths, labels, 0.2, seed, part)]


@pytest.mark.parametrize("number", [1, 2, 3])
def test_ucf101_uses_the_official_groups(monkeypatch, number):
    monkeypatch.setattr(config, "UCF_SPLIT", number)
    train, val = split(UCF)
    _, test = split(UCF, "test")
    groups = lambda rows: {int(re.search(r"_g(\d+)_", p).group(1)) for p, _ in rows}
    assert groups(test) == set(range(7 * number - 6, 7 * number + 1)) and groups(val) == {22, 23, 24, 25}
    assert not groups(train) & (groups(val) | groups(test)) and len(train) + len(val) + len(test) == len(UCF)


def test_other_datasets_keep_source_videos_together(capsys):
    rows = [(f"K/{y}/{y}video{v:05d}_{s:06d}_{s + 10:06d}.mp4", y) for y in range(4) for v in range(20) for s in (1, 20, 40)]
    train, val = split(rows)
    video = lambda part: {dataset.source_video(p) for p, _ in part}
    assert not video(train) & video(val) and 0.15 < len(val) / len(rows) < 0.3 and {y for _, y in val} == set(range(4))
    assert split(rows) == [train, val] and "WARNING" not in capsys.readouterr().out
    split([(f"X/clip{i}.mp4", i % 2) for i in range(20)])
    assert "WARNING" in capsys.readouterr().out


def test_no_fixed_results_and_no_invented_history():
    for f in list((APP / "gui").rglob("*.py")) + list((APP / "har").rglob("*.py")):
        text = f.read_text(encoding="utf8")
        ast.parse(text)
        for bad in ("0.47G", "93.83", "82.06", "Synthesi", "synthesi", "Fuzzy matching", "paper_acc"):
            assert bad not in text, f"{f.name}: {bad}"


def test_web_copy_uses_the_same_split_code():
    web = APP.parent / "Web-api" / "har" / "dataset.py"
    assert web.read_text(encoding="utf8") == (APP / "har" / "dataset.py").read_text(encoding="utf8")


def test_benchmark_report_holds_only_given_and_measured_values():
    from har import sota_benchmark as s
    ours = dict(label="A", confidence=.5, latency_ms=10.0, params="1K", params_raw=1000, flops="not measured", type="x", year=2026)
    other = dict(label="B", confidence=.4, latency_ms=20.0, params="3.7M", flops="41G", year=2020, type="t", top5=[{"label": "B", "confidence": .4}], status="success")
    broken = dict(label="Error", confidence=0, latency_ms=0, params="3M", flops="?", year=2020, type="t", top5=[], status="error", error_msg="e")
    report = s.generate_benchmark_report(ours, {"M": other, "N": broken}, "video.mp4")
    assert "not measured" in report and "Acc" not in report and "copied from their publications" in report


def test_web_server_reports_only_measured_metrics():
    text = (APP.parent / "Web-api" / "app.py").read_text(encoding="utf8")
    ast.parse(text)
    assert "fallback_top_10" not in text and "else 0.5" not in text and "were measured for" in text
