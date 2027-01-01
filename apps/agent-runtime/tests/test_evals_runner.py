from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from ras_evals.graders import discover_cases, load_case
from ras_runtime.eval_runner import (
    ROOT,
    format_failed_run,
    main,
    run_case_once,
    run_suite,
)


def test_first_core_batch_passes_k5_scripted(tmp_path: Path) -> None:
    cases_root = ROOT / "packages" / "evals-and-traces" / "cases"
    cases = discover_cases(cases_root)
    assert len(cases) == 8
    report = asyncio.run(run_suite(cases, 5, tmp_path))
    assert report["summary"]["cases"] == 8
    assert report["summary"]["passed_runs"] == 40
    assert report["summary"]["total_runs"] == 40
    assert report["summary"]["pass_rate"] == 1.0
    assert report["summary"]["pass_k"] == 1.0
    for case_report in report["cases"]:
        assert case_report["pass_rate"] == 1.0
        assert case_report["pass_k"] == 1.0


def test_cli_filters_case_and_writes_json(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    json_out = tmp_path / "report.json"
    trace_root = tmp_path / "traces"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ras-eval",
            "-k",
            "1",
            "--case",
            "double_charge_featured",
            "--json",
            str(json_out),
            "--trace-root",
            str(trace_root),
        ],
    )
    main()
    captured = capsys.readouterr()
    assert "double_charge_featured" in captured.out
    assert "pass^k=1.000" in captured.out
    report = json.loads(json_out.read_text())
    assert report["summary"]["cases"] == 1
    assert report["summary"]["pass_k"] == 1.0
    assert report["cases"][0]["id"] == "double_charge_featured"


def test_failing_case_reports_trace_path_and_failing_check(tmp_path: Path) -> None:
    case: dict[str, Any] = load_case(
        ROOT / "packages" / "evals-and-traces" / "cases" / "core" / "double_charge_featured.yaml"
    )
    case["expect"]["outcome"]["refunds"]["count"] = 99
    trace_dir = tmp_path / "trace"
    run = asyncio.run(run_case_once(case, trace_dir))
    assert run["passed"] is False
    assert any("refunds.count" in failure for failure in run["failures"])
    divergence = run["first_divergent_step"]
    assert divergence is not None
    assert divergence["trace_path"] is not None
    assert Path(divergence["trace_path"]).exists()
    message = format_failed_run(str(case["id"]), {"index": 1, **run})
    assert "first divergent step" in message
    assert "trace:" in message
    assert str(divergence["trace_path"]) in message
    assert "refunds.count" in message
