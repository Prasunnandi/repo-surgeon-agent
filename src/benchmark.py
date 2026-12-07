"""Benchmark suite evaluator for repo-surgeon-agent migration & PR verification."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.agents import PRMigrationReport, RepoSurgeonOrchestrator

DEFAULT_BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "data" / "migration_benchmarks.json"


@dataclass
class BenchmarkCaseOutcome:
    """Result for a single benchmark task in data/migration_benchmarks.json."""

    case_id: str
    category: str
    difficulty: str
    passed: bool
    verdict: str
    confidence_score: float
    mean_ast_preservation: float
    sandbox_passed: bool
    expected_rules_hit: bool
    forbidden_rules_clean: bool
    wave_count: int
    critical_path_length: int
    scc_count: int
    repair_attempts: int
    duration_ms: float
    rules_applied: List[str] = field(default_factory=list)
    failure_reasons: List[str] = field(default_factory=list)


@dataclass
class BenchmarkSuiteSummary:
    """Aggregate telemetry across all benchmark cases."""

    total_cases: int
    passed_cases: int
    pass_rate: float
    pass_at_1_rate: float
    negative_control_clean_rate: float
    mean_confidence: float
    mean_ast_preservation: float
    mean_wave_speedup: float
    total_duration_ms: float
    per_category: Dict[str, Dict[str, Any]]
    outcomes: List[BenchmarkCaseOutcome]


def load_benchmarks(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Loads benchmark records from JSON fixture."""
    target = path or DEFAULT_BENCHMARK_PATH
    with target.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if isinstance(payload, dict) and "cases" in payload:
        return list(payload["cases"])
    if isinstance(payload, list):
        return list(payload)
    raise ValueError(f"Unsupported benchmark schema in {target}")


def evaluate_case(
    case: Dict[str, Any],
    orchestrator: Optional[RepoSurgeonOrchestrator] = None,
    max_workers: int = 3,
) -> BenchmarkCaseOutcome:
    """Executes the full multi-agent pipeline on one benchmark case and asserts invariants."""
    orch = orchestrator or RepoSurgeonOrchestrator()
    files: Dict[str, str] = case["files"]
    expected_rules = set(case.get("expected_rules", []))
    forbidden_rules = set(case.get("forbidden_rules", []))
    expected_min_waves = int(case.get("expected_min_waves", 1))
    expected_scc_count = case.get("expected_scc_count")
    test_cmd = case.get("test_command", "auto")

    report: PRMigrationReport = orch.run(
        files=files,
        test_command=test_cmd,
        max_workers=max_workers,
        verify_baseline=False,
    )

    applied = set(report.rules_applied_all)
    missing_expected = sorted(expected_rules - applied)
    triggered_forbidden = sorted(forbidden_rules & applied)

    failure_reasons: List[str] = []
    if not report.sandbox_after.passed:
        failure_reasons.append(f"Sandbox failed (exit={report.sandbox_after.exit_code})")
    if report.verdict != "APPROVE":
        failure_reasons.append(f"Verdict={report.verdict} (expected APPROVE)")
    if missing_expected:
        failure_reasons.append(f"Missing expected rules: {missing_expected}")
    if triggered_forbidden:
        failure_reasons.append(f"Triggered forbidden rules: {triggered_forbidden}")
    if len(report.schedule.waves) < expected_min_waves:
        failure_reasons.append(
            f"Wave count {len(report.schedule.waves)} < expected_min_waves {expected_min_waves}"
        )
    if expected_scc_count is not None and len(report.schedule.scc_cycles) != int(expected_scc_count):
        failure_reasons.append(
            f"SCC count {len(report.schedule.scc_cycles)} != expected {expected_scc_count}"
        )

    return BenchmarkCaseOutcome(
        case_id=case["case_id"],
        category=case["category"],
        difficulty=case.get("difficulty", "medium"),
        passed=len(failure_reasons) == 0,
        verdict=report.verdict,
        confidence_score=report.confidence_score,
        mean_ast_preservation=report.critic.mean_ast_preservation,
        sandbox_passed=report.sandbox_after.passed,
        expected_rules_hit=len(missing_expected) == 0,
        forbidden_rules_clean=len(triggered_forbidden) == 0,
        wave_count=len(report.schedule.waves),
        critical_path_length=report.schedule.critical_path_length,
        scc_count=len(report.schedule.scc_cycles),
        repair_attempts=report.repair_attempts,
        duration_ms=report.total_duration_ms,
        rules_applied=sorted(applied),
        failure_reasons=failure_reasons,
    )


def run_benchmark_suite(
    path: Optional[Path] = None,
    limit: Optional[int] = None,
    category: Optional[str] = None,
    max_workers: int = 3,
) -> BenchmarkSuiteSummary:
    """Runs the benchmark suite and aggregates accuracy, AST preservation, and speedup telemetry."""
    cases = load_benchmarks(path)
    if category:
        cases = [c for c in cases if c.get("category") == category]
    if limit is not None:
        cases = cases[:limit]

    orch = RepoSurgeonOrchestrator()
    outcomes: List[BenchmarkCaseOutcome] = []
    speedups: List[float] = []
    total_ms = 0.0

    for case in cases:
        out = evaluate_case(case, orchestrator=orch, max_workers=max_workers)
        outcomes.append(out)
        total_ms += out.duration_ms
        n_files = sum(1 for k in case["files"] if k.endswith(".py"))
        c_len = max(1, out.critical_path_length)
        speedups.append(n_files / c_len)

    n = len(outcomes)
    passed_cases = sum(1 for o in outcomes if o.passed)
    pass_at_1 = sum(1 for o in outcomes if o.passed and o.repair_attempts == 0)
    neg_clean = sum(1 for o in outcomes if o.forbidden_rules_clean)

    per_cat: Dict[str, Dict[str, Any]] = {}
    for o in outcomes:
        bucket = per_cat.setdefault(o.category, {"total": 0, "passed": 0, "mean_confidence": 0.0})
        bucket["total"] += 1
        if o.passed:
            bucket["passed"] += 1
        bucket["mean_confidence"] += o.confidence_score
    for bucket in per_cat.values():
        t = max(1, bucket["total"])
        bucket["pass_rate"] = round(bucket["passed"] / t, 4)
        bucket["mean_confidence"] = round(bucket["mean_confidence"] / t, 4)

    return BenchmarkSuiteSummary(
        total_cases=n,
        passed_cases=passed_cases,
        pass_rate=round(passed_cases / max(1, n), 4),
        pass_at_1_rate=round(pass_at_1 / max(1, n), 4),
        negative_control_clean_rate=round(neg_clean / max(1, n), 4),
        mean_confidence=round(sum(o.confidence_score for o in outcomes) / max(1, n), 4),
        mean_ast_preservation=round(sum(o.mean_ast_preservation for o in outcomes) / max(1, n), 4),
        mean_wave_speedup=round(sum(speedups) / max(1, len(speedups)), 4),
        total_duration_ms=round(total_ms, 2),
        per_category=per_cat,
        outcomes=outcomes,
    )
