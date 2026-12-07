"""FastAPI REST service exposing repo-surgeon-agent planning, migration, verification, and benchmarks."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from src import __version__
from src.agents import CriticAgent, PlannerAgent, PRVerifierAgent, RepoSurgeonOrchestrator
from src.benchmark import DEFAULT_BENCHMARK_PATH, load_benchmarks, run_benchmark_suite
from src.rules_engine import RULE_METADATA, MigrationRuleEngine
from src.sandbox import SandboxRunner

app = FastAPI(
    title="repo-surgeon-agent",
    version=__version__,
    description="Autonomous Multi-Agent Code Migrator & PR Verifier powered by Tree-sitter AST queries, "
    "SCC topological wave planning, and isolated sandbox verification.",
)

_DEFAULT_WORKERS = int(os.getenv("MAX_CONCURRENT_AGENTS", "4"))
_rule_engine = MigrationRuleEngine()
_sandbox = SandboxRunner()
_planner = PlannerAgent()
_verifier = PRVerifierAgent(sandbox=_sandbox, critic=CriticAgent())
_orchestrator = RepoSurgeonOrchestrator(planner=_planner, verifier=_verifier)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    version: str
    sandbox_backend: str
    loaded_rules: int
    max_concurrent_agents: int


class RuleInfo(BaseModel):
    rule_id: str
    description: str


class PlanGraphRequest(BaseModel):
    files: Dict[str, str] = Field(..., min_length=1)
    max_workers: int = Field(default=_DEFAULT_WORKERS, ge=1, le=32)


class ModuleNodeResponse(BaseModel):
    module_name: str
    file_path: str
    imports: List[str]
    pydantic_models: List[str]
    mccabe_total: int
    pagerank_centrality: float
    dependent_count: int
    risk_score: float
    wave_index: int


class PlanGraphResponse(BaseModel):
    waves: List[List[str]]
    worker_assignments: List[Dict[int, List[str]]]
    critical_path_length: int
    scc_cycles: List[List[str]]
    wave_speedup: float
    modules: Dict[str, ModuleNodeResponse]


class MigrateRepoRequest(BaseModel):
    files: Dict[str, str] = Field(..., min_length=1)
    test_command: str = "auto"
    max_workers: int = Field(default=_DEFAULT_WORKERS, ge=1, le=32)
    verify_baseline: bool = False


class VerifyPatchRequest(BaseModel):
    before_files: Dict[str, str] = Field(..., min_length=1)
    after_files: Dict[str, str] = Field(..., min_length=1)
    test_command: str = "auto"


class SandboxResultSchema(BaseModel):
    backend: str
    passed: bool
    exit_code: int
    syntax_valid: bool
    syntax_errors: List[str]
    tests_run: int
    tests_passed: int
    tests_failed: int
    pass_rate: float
    duration_ms: float
    timed_out: bool
    stdout: str
    stderr: str


class FileMetricSchema(BaseModel):
    file_path: str
    changed: bool
    rules_applied: List[str]
    patch_count: int
    ast_preservation: float
    mccabe_before: int
    mccabe_after: int
    mccabe_delta: int
    risk_score: float
    wave_index: int
    skipped_false_positives: List[str]


class CriticEvaluationSchema(BaseModel):
    verdict: str
    confidence_score: float
    mean_ast_preservation: float
    blast_radius_risk_index: float
    mean_mccabe_delta: float
    file_metrics: List[FileMetricSchema]
    rationale: List[str]


class TraceEventSchema(BaseModel):
    agent: str
    phase: str
    message: str
    elapsed_ms: float


class MigrationReportResponse(BaseModel):
    verdict: str
    confidence_score: float
    rules_applied: List[str]
    waves: List[List[str]]
    critical_path_length: int
    scc_cycles: List[List[str]]
    migrated_files: Dict[str, str]
    unified_diffs: Dict[str, str]
    sandbox_before: Optional[SandboxResultSchema] = None
    sandbox_after: SandboxResultSchema
    critic: CriticEvaluationSchema
    repair_attempts: int
    repair_actions: List[str]
    total_duration_ms: float
    trace: List[TraceEventSchema]


def _serialize_sandbox(res: Any) -> SandboxResultSchema:
    return SandboxResultSchema(
        backend=res.backend,
        passed=res.passed,
        exit_code=res.exit_code,
        syntax_valid=res.syntax_valid,
        syntax_errors=res.syntax_errors,
        tests_run=res.tests_run,
        tests_passed=res.tests_passed,
        tests_failed=res.tests_failed,
        pass_rate=res.pass_rate,
        duration_ms=res.duration_ms,
        timed_out=res.timed_out,
        stdout=res.stdout,
        stderr=res.stderr,
    )


def _serialize_critic(critic: Any) -> CriticEvaluationSchema:
    return CriticEvaluationSchema(
        verdict=critic.verdict,
        confidence_score=critic.confidence_score,
        mean_ast_preservation=critic.mean_ast_preservation,
        blast_radius_risk_index=critic.blast_radius_risk_index,
        mean_mccabe_delta=critic.mean_mccabe_delta,
        file_metrics=[
            FileMetricSchema(
                file_path=m.file_path,
                changed=m.changed,
                rules_applied=m.rules_applied,
                patch_count=m.patch_count,
                ast_preservation=m.ast_preservation,
                mccabe_before=m.mccabe_before,
                mccabe_after=m.mccabe_after,
                mccabe_delta=m.mccabe_delta,
                risk_score=m.risk_score,
                wave_index=m.wave_index,
                skipped_false_positives=m.skipped_false_positives,
            )
            for m in critic.file_metrics
        ],
        rationale=critic.rationale,
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=__version__,
        sandbox_backend=_sandbox.active_backend,
        loaded_rules=len(_rule_engine.queries),
        max_concurrent_agents=_DEFAULT_WORKERS,
    )


@app.get("/rules", response_model=List[RuleInfo])
def list_rules() -> List[RuleInfo]:
    return [
        RuleInfo(
            rule_id=rid,
            description=RULE_METADATA.get(rid, "Custom Tree-sitter S-expression migration rule"),
        )
        for rid in _rule_engine.queries
    ]


@app.post("/plan", response_model=PlanGraphResponse)
def plan_migration(req: PlanGraphRequest) -> PlanGraphResponse:
    try:
        schedule = _planner.plan(req.files, max_workers=req.max_workers)
    except SyntaxError as exc:
        raise HTTPException(status_code=422, detail=f"Syntax error in input source: {exc}") from exc

    n_mods = max(1, len(schedule.modules))
    c_len = max(1, schedule.critical_path_length)
    return PlanGraphResponse(
        waves=schedule.waves,
        worker_assignments=schedule.worker_assignments,
        critical_path_length=schedule.critical_path_length,
        scc_cycles=schedule.scc_cycles,
        wave_speedup=round(n_mods / c_len, 4),
        modules={
            k: ModuleNodeResponse(
                module_name=v.module_name,
                file_path=v.file_path,
                imports=v.imports,
                pydantic_models=v.pydantic_models,
                mccabe_total=v.mccabe_total,
                pagerank_centrality=round(v.pagerank_centrality, 6),
                dependent_count=v.dependent_count,
                risk_score=v.risk_score,
                wave_index=v.wave_index,
            )
            for k, v in schedule.modules.items()
        },
    )


@app.post("/migrate", response_model=MigrationReportResponse)
def migrate_repository(req: MigrateRepoRequest) -> MigrationReportResponse:
    try:
        report = _orchestrator.run(
            files=req.files,
            test_command=req.test_command,
            max_workers=req.max_workers,
            verify_baseline=req.verify_baseline,
        )
    except SyntaxError as exc:
        raise HTTPException(status_code=422, detail=f"Syntax error in input repository: {exc}") from exc

    return MigrationReportResponse(
        verdict=report.verdict,
        confidence_score=report.confidence_score,
        rules_applied=report.rules_applied_all,
        waves=report.schedule.waves,
        critical_path_length=report.schedule.critical_path_length,
        scc_cycles=report.schedule.scc_cycles,
        migrated_files=report.migrated_files,
        unified_diffs=report.unified_diffs,
        sandbox_before=_serialize_sandbox(report.sandbox_before) if report.sandbox_before else None,
        sandbox_after=_serialize_sandbox(report.sandbox_after),
        critic=_serialize_critic(report.critic),
        repair_attempts=report.repair_attempts,
        repair_actions=report.repair_actions,
        total_duration_ms=report.total_duration_ms,
        trace=[
            TraceEventSchema(
                agent=ev.agent,
                phase=ev.phase,
                message=ev.message,
                elapsed_ms=ev.elapsed_ms,
            )
            for ev in report.trace
        ],
    )


@app.post("/verify", response_model=Dict[str, Any])
def verify_patch(req: VerifyPatchRequest) -> Dict[str, Any]:
    schedule = _planner.plan(req.before_files)
    sandbox_res = _verifier.verify(req.after_files, test_command=req.test_command)
    critic = _verifier.review(
        before_files=req.before_files,
        after_files=req.after_files,
        schedule=schedule,
        file_results={},
        sandbox_after=sandbox_res,
        repair_attempts=0,
    )
    return {
        "verdict": critic.verdict,
        "confidence_score": critic.confidence_score,
        "sandbox": _serialize_sandbox(sandbox_res).model_dump(),
        "critic": _serialize_critic(critic).model_dump(),
    }


@app.get("/benchmarks")
def get_benchmarks(
    run: bool = Query(default=False, description="Execute benchmark suite if true; otherwise return metadata."),
    limit: Optional[int] = Query(default=None, ge=1, le=200),
    category: Optional[str] = Query(default=None),
) -> Dict[str, Any]:
    if not DEFAULT_BENCHMARK_PATH.exists():
        raise HTTPException(status_code=404, detail="Benchmark dataset file not found.")
    if not run:
        cases = load_benchmarks(DEFAULT_BENCHMARK_PATH)
        cats: Dict[str, int] = {}
        for c in cases:
            cats[c["category"]] = cats.get(c["category"], 0) + 1
        return {
            "total_cases": len(cases),
            "categories": cats,
            "dataset_path": str(DEFAULT_BENCHMARK_PATH.name),
        }

    summary = run_benchmark_suite(DEFAULT_BENCHMARK_PATH, limit=limit, category=category)
    return {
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
    }
