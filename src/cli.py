"""Command-line interface for repo-surgeon-agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

from src.agents import PlannerAgent, RepoSurgeonOrchestrator
from src.benchmark import DEFAULT_BENCHMARK_PATH, run_benchmark_suite


def _load_repo_dir(repo_dir: Path) -> Dict[str, str]:
    files: Dict[str, str] = {}
    for path in sorted(repo_dir.rglob("*.py")):
        if "__pycache__" in path.parts or ".venv" in path.parts or "venv" in path.parts:
            continue
        rel = path.relative_to(repo_dir).as_posix()
        files[rel] = path.read_text(encoding="utf-8")
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="repo-surgeon",
        description="Autonomous Multi-Agent Code Migrator & PR Verifier CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Compute topological migration waves and PageRank risk scores")
    p_plan.add_argument("repo_dir", type=Path, help="Path to target Python repository")
    p_plan.add_argument("--workers", type=int, default=3)

    p_mig = sub.add_parser("migrate", help="Run multi-agent migration & sandbox verification on a repository")
    p_mig.add_argument("repo_dir", type=Path, help="Path to target Python repository")
    p_mig.add_argument("--workers", type=int, default=3)
    p_mig.add_argument("--test-cmd", default="auto")
    p_mig.add_argument("--write", action="store_true", help="Write migrated files back to repo_dir if APPROVED")

    p_bench = sub.add_parser("benchmark", help="Run migration & verification benchmark suite")
    p_bench.add_argument("--dataset", type=Path, default=DEFAULT_BENCHMARK_PATH)
    p_bench.add_argument("--category", default=None)
    p_bench.add_argument("--limit", type=int, default=None)
    p_bench.add_argument("--workers", type=int, default=3)
    p_bench.add_argument("--json", action="store_true", help="Print JSON summary")

    args = parser.parse_args(argv)

    if args.command == "plan":
        files = _load_repo_dir(args.repo_dir)
        schedule = PlannerAgent().plan(files, max_workers=args.workers)
        print(
            json.dumps(
                {
                    "waves": schedule.waves,
                    "critical_path_length": schedule.critical_path_length,
                    "scc_cycles": schedule.scc_cycles,
                    "modules": {
                        k: {"wave": v.wave_index, "risk_score": v.risk_score, "mccabe": v.mccabe_total}
                        for k, v in schedule.modules.items()
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.command == "migrate":
        files = _load_repo_dir(args.repo_dir)
        report = RepoSurgeonOrchestrator().run(files, test_command=args.test_cmd, max_workers=args.workers)
        print(f"Verdict: {report.verdict} (confidence={report.confidence_score:.4f})")
        print(f"Rules applied: {report.rules_applied_all}")
        print(f"Sandbox: passed={report.sandbox_after.passed} ({report.sandbox_after.tests_passed}/{report.sandbox_after.tests_run})")
        for fp, diff in report.unified_diffs.items():
            print(diff)
        if args.write and report.verdict == "APPROVE":
            for fp, content in report.migrated_files.items():
                (args.repo_dir / fp).write_text(content, encoding="utf-8")
            print(f"Wrote {len(report.unified_diffs)} updated file(s) to {args.repo_dir}")
        return 0 if report.verdict == "APPROVE" else 1

    if args.command == "benchmark":
        summary = run_benchmark_suite(
            path=args.dataset,
            limit=args.limit,
            category=args.category,
            max_workers=args.workers,
        )
        if args.json:
            print(
                json.dumps(
                    {
                        "total_cases": summary.total_cases,
                        "passed_cases": summary.passed_cases,
                        "pass_rate": summary.pass_rate,
                        "pass_at_1_rate": summary.pass_at_1_rate,
                        "negative_control_clean_rate": summary.negative_control_clean_rate,
                        "mean_confidence": summary.mean_confidence,
                        "mean_ast_preservation": summary.mean_ast_preservation,
                        "mean_wave_speedup": summary.mean_wave_speedup,
                        "total_duration_ms": summary.total_duration_ms,
                        "per_category": summary.per_category,
                    },
                    indent=2,
                )
            )
        else:
            print(
                f"Benchmark: {summary.passed_cases}/{summary.total_cases} passed "
                f"(pass_rate={summary.pass_rate:.2%}, pass@1={summary.pass_at_1_rate:.2%}, "
                f"neg_clean={summary.negative_control_clean_rate:.2%}, "
                f"mean_conf={summary.mean_confidence:.4f}, mean_ast={summary.mean_ast_preservation:.4f}, "
                f"speedup={summary.mean_wave_speedup:.2f}x)"
            )
            for out in summary.outcomes:
                if not out.passed:
                    print(f"  FAIL {out.case_id}: {out.failure_reasons}")
        return 0 if summary.passed_cases == summary.total_cases else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
