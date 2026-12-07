"""Autonomous Multi-Agent Code Migrator & PR Verifier orchestration pipeline."""

from __future__ import annotations

import ast
import difflib
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from src.ast_parser import (
    BytePatch,
    apply_byte_patches,
    compute_ast_preservation_score,
    compute_mccabe_complexity,
)
from src.dep_graph import DependencyGraphBuilder, MigrationSchedule
from src.rules_engine import FileMigrationResult, MigrationRuleEngine
from src.sandbox import SandboxExecutionResult, SandboxRunner


@dataclass
class AgentTraceEvent:
    """Deterministic timestamped trace entry emitted by each agent role."""

    agent: str
    phase: str
    message: str
    elapsed_ms: float


@dataclass
class FileReviewMetric:
    """Per-file structural safety and complexity review produced by CriticAgent."""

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
    skipped_false_positives: List[str] = field(default_factory=list)


@dataclass
class CriticEvaluation:
    """Aggregate PR quality, blast-radius risk, and acceptance confidence verdict."""

    verdict: str  # "APPROVE" | "REQUEST_CHANGES" | "REJECT"
    confidence_score: float
    mean_ast_preservation: float
    blast_radius_risk_index: float
    mean_mccabe_delta: float
    file_metrics: List[FileReviewMetric] = field(default_factory=list)
    rationale: List[str] = field(default_factory=list)


@dataclass
class PRMigrationReport:
    """Complete end-to-end migration artifact, diffs, sandbox checks, and PR decision."""

    verdict: str
    confidence_score: float
    schedule: MigrationSchedule
    migrated_files: Dict[str, str]
    file_results: Dict[str, FileMigrationResult]
    unified_diffs: Dict[str, str]
    sandbox_before: Optional[SandboxExecutionResult]
    sandbox_after: SandboxExecutionResult
    critic: CriticEvaluation
    repair_attempts: int
    repair_actions: List[str]
    total_duration_ms: float
    trace: List[AgentTraceEvent] = field(default_factory=list)

    @property
    def rules_applied_all(self) -> List[str]:
        seen: Set[str] = set()
        for res in self.file_results.values():
            seen.update(res.rules_applied)
        return sorted(seen)


class PlannerAgent:
    """Builds the cross-module dependency DAG, Tarjan SCC condensation, and LPT wave plan."""

    def __init__(self, graph_builder: Optional[DependencyGraphBuilder] = None) -> None:
        self.graph_builder = graph_builder or DependencyGraphBuilder()

    def plan(self, files: Dict[str, str], max_workers: int = 3) -> MigrationSchedule:
        py_files = {k: v for k, v in files.items() if k.endswith(".py")}
        return self.graph_builder.build(py_files, max_workers=max_workers)


class SelfRepairEngine:
    """Diagnoses sandbox tracebacks and synthesizes targeted AST/byte repair patches."""

    _TB_FILE_LINE_RE = re.compile(r'File "([^"]+)", line (\d+)')

    def repair_from_traceback(
        self,
        migrated_files: Dict[str, str],
        sandbox_res: SandboxExecutionResult,
    ) -> Tuple[Dict[str, str], List[str]]:
        """Attempts deterministic self-healing based on sandbox stderr/stdout diagnostics."""
        diag = f"{sandbox_res.stdout}\n{sandbox_res.stderr}"
        updated = dict(migrated_files)
        actions: List[str] = []

        # Find referenced files and line numbers inside traceback
        tb_locs: List[Tuple[str, int]] = []
        for m in self._TB_FILE_LINE_RE.finditer(diag):
            raw_path = m.group(1).replace("\\", "/")
            lineno = int(m.group(2))
            matched_key = self._match_repo_file(raw_path, updated)
            if matched_key:
                tb_locs.append((matched_key, lineno))

        # Repair 1: Missing Pydantic or Typing NameError
        m_name = re.search(r"NameError: name '([a-zA-Z0-9_]+)' is not defined", diag)
        if m_name:
            missing_sym = m_name.group(1)
            target_file = tb_locs[-1][0] if tb_locs else None
            if target_file and missing_sym in ("ConfigDict", "field_validator", "ValidationInfo", "BaseModel"):
                updated[target_file] = self._ensure_import(updated[target_file], "pydantic", missing_sym)
                actions.append(f"Injected `from pydantic import {missing_sym}` into {target_file}")
            elif target_file and missing_sym in ("List", "Dict", "Set", "Tuple", "Optional", "Union", "Any", "Callable"):
                updated[target_file] = self._ensure_import(updated[target_file], "typing", missing_sym)
                actions.append(f"Restored `from typing import {missing_sym}` into {target_file}")

        # Repair 2: Runtime PEP 604 string forward-ref TypeError (`'str' and 'NoneType'`)
        if "unsupported operand type(s) for |" in diag and "NoneType" in diag:
            for fpath, _ in tb_locs or [(k, 1) for k in updated if k.endswith(".py")]:
                if "from __future__ import annotations" not in updated[fpath]:
                    updated[fpath] = self._inject_future_annotations(updated[fpath])
                    actions.append(f"Injected `from __future__ import annotations` into {fpath}")
                    break

        # Repair 3: False-positive AttributeError on .model_dump / .model_dump_json
        m_attr = re.search(r"AttributeError: '([^']+)' object has no attribute '(model_dump|model_dump_json|model_validate)'", diag)
        if m_attr and tb_locs:
            bad_attr = m_attr.group(2)
            revert_map = {
                "model_dump": "dict",
                "model_dump_json": "json",
                "model_validate": "parse_obj",
            }
            orig_attr = revert_map[bad_attr]
            for fpath, lineno in reversed(tb_locs):
                reverted_src, did_revert = self._revert_attr_on_line(updated[fpath], lineno, bad_attr, orig_attr)
                if did_revert:
                    updated[fpath] = reverted_src
                    actions.append(f"Reverted false-positive `.{bad_attr}()` -> `.{orig_attr}()` at {fpath}:{lineno}")
                    break

        # Repair 4: Pydantic @field_validator requires @classmethod
        if "PydanticUserError" in diag or "classmethod" in diag.lower():
            for fpath, lineno in reversed(tb_locs):
                fixed_src, did_fix = self._ensure_classmethod_above_def(updated[fpath], lineno)
                if did_fix:
                    updated[fpath] = fixed_src
                    actions.append(f"Added missing `@classmethod` near {fpath}:{lineno}")
                    break

        return updated, actions

    @staticmethod
    def _match_repo_file(raw_path: str, files: Dict[str, str]) -> Optional[str]:
        norm = raw_path.replace("\\", "/")
        for key in files:
            k_norm = key.replace("\\", "/")
            if norm == k_norm or norm.endswith("/" + k_norm):
                return key
        return None

    @staticmethod
    def _ensure_import(source: str, module: str, symbol: str) -> str:
        tree = ast.parse(source)
        src_bytes = source.encode("utf-8")
        lines = src_bytes.splitlines(keepends=True)
        offsets: List[int] = []
        acc = 0
        for ln in lines:
            offsets.append(acc)
            acc += len(ln)
        offsets = offsets or [0]

        for stmt in tree.body:
            if isinstance(stmt, ast.ImportFrom) and stmt.module == module and stmt.level == 0:
                if any(a.name == symbol for a in stmt.names):
                    return source
                sb = offsets[stmt.lineno - 1] + stmt.col_offset
                eb = offsets[(stmt.end_lineno or stmt.lineno) - 1] + (stmt.end_col_offset or 0)
                names = [f"{a.name} as {a.asname}" if a.asname else a.name for a in stmt.names] + [symbol]
                patch = BytePatch(sb, eb, f"from {module} import {', '.join(names)}", "self_repair_import")
                return apply_byte_patches(source, [patch])
        return f"from {module} import {symbol}\n" + source

    @staticmethod
    def _inject_future_annotations(source: str) -> str:
        tree = ast.parse(source)
        insert_line = 0
        if (
            tree.body
            and isinstance(tree.body[0], ast.Expr)
            and isinstance(tree.body[0].value, ast.Constant)
            and isinstance(tree.body[0].value.value, str)
        ):
            insert_line = tree.body[0].end_lineno or 1
        lines = source.splitlines(keepends=True)
        lines.insert(insert_line, "from __future__ import annotations\n")
        return "".join(lines)

    @staticmethod
    def _revert_attr_on_line(source: str, lineno: int, bad_attr: str, orig_attr: str) -> Tuple[str, bool]:
        lines = source.splitlines(keepends=True)
        if 1 <= lineno <= len(lines):
            pattern = re.compile(rf"\.{re.escape(bad_attr)}\b")
            new_line, count = pattern.subn(f".{orig_attr}", lines[lineno - 1])
            if count > 0:
                lines[lineno - 1] = new_line
                return "".join(lines), True
        return source, False

    @staticmethod
    def _ensure_classmethod_above_def(source: str, lineno: int) -> Tuple[str, bool]:
        lines = source.splitlines(keepends=True)
        for idx in range(max(0, lineno - 3), min(len(lines), lineno + 3)):
            if re.match(r"^\s*(?:async\s+)?def\s+", lines[idx]):
                if idx > 0 and "@classmethod" in lines[idx - 1]:
                    return source, False
                indent = re.match(r"^(\s*)", lines[idx]).group(1)  # type: ignore[union-attr]
                lines.insert(idx, f"{indent}@classmethod\n")
                return "".join(lines), True
        return source, False


class SurgeonAgent:
    """Executes topological migration waves in parallel and propagates cross-module Pydantic symbols."""

    def __init__(self, rule_engine: Optional[MigrationRuleEngine] = None) -> None:
        self.rule_engine = rule_engine or MigrationRuleEngine()

    def migrate_waves(
        self,
        files: Dict[str, str],
        schedule: MigrationSchedule,
        max_workers: int = 3,
    ) -> Tuple[Dict[str, str], Dict[str, FileMigrationResult], List[str]]:
        migrated_files = dict(files)
        file_results: Dict[str, FileMigrationResult] = {}
        wave_logs: List[str] = []
        known_pydantic_models: Set[str] = set()

        # Pre-seed Pydantic models known from dependency graph static scan
        for info in schedule.modules.values():
            known_pydantic_models.update(info.pydantic_models)

        for wave_idx, wave_mods in enumerate(schedule.waves):
            wave_files: List[Tuple[str, str]] = []
            for mod in wave_mods:
                info = schedule.modules.get(mod)
                if info is not None and info.file_path in migrated_files:
                    wave_files.append((info.file_path, migrated_files[info.file_path]))

            if not wave_files:
                continue

            snapshot_models = set(known_pydantic_models)
            worker_count = max(1, min(max_workers, len(wave_files)))

            def _migrate_one(item: Tuple[str, str]) -> FileMigrationResult:
                fpath, src = item
                return self.rule_engine.migrate_file(
                    file_path=fpath,
                    source=src,
                    external_pydantic_models=snapshot_models,
                )

            with ThreadPoolExecutor(max_workers=worker_count) as pool:
                futures = {pool.submit(_migrate_one, item): item[0] for item in wave_files}
                for fut in as_completed(futures):
                    res = fut.result()
                    file_results[res.file_path] = res
                    migrated_files[res.file_path] = res.migrated_source
                    known_pydantic_models.update(res.discovered_pydantic_models)

            changed_in_wave = [fp for fp, _ in wave_files if file_results[fp].changed]
            wave_logs.append(
                f"Wave {wave_idx}: processed {len(wave_files)} module(s) with {worker_count} worker(s); "
                f"modified {len(changed_in_wave)}"
            )

        return migrated_files, file_results, wave_logs


class CriticAgent:
    """Computes AST preservation, McCabe complexity deltas, blast-radius risk, and logistic PR confidence."""

    # Calibrated logistic regression coefficients for PR acceptance confidence C_PR
    BETA_0: float = -1.80
    BETA_PASS: float = 3.20
    BETA_AST: float = 1.60
    BETA_RISK: float = 2.00
    BETA_RETRY: float = 0.25
    BETA_COMPLEXITY: float = 0.15

    def evaluate(
        self,
        before_files: Dict[str, str],
        after_files: Dict[str, str],
        schedule: MigrationSchedule,
        file_results: Dict[str, FileMigrationResult],
        sandbox_after: SandboxExecutionResult,
        repair_attempts: int = 0,
    ) -> CriticEvaluation:
        metrics: List[FileReviewMetric] = []
        ast_scores: List[float] = []
        mccabe_deltas: List[int] = []
        risk_num = 0.0
        risk_den = 0.0
        rationale: List[str] = []

        info_by_path = {info.file_path: info for info in schedule.modules.values()}

        for fpath in sorted(before_files):
            if not fpath.endswith(".py"):
                continue
            b_src = before_files[fpath]
            a_src = after_files.get(fpath, b_src)
            changed = b_src != a_src
            res = file_results.get(fpath)
            info = info_by_path.get(fpath)
            risk_score = info.risk_score if info else 0.1
            wave_idx = info.wave_index if info else 0

            try:
                ast_sim = compute_ast_preservation_score(b_src, a_src) if changed else 1.0
                m_before, _ = compute_mccabe_complexity(b_src)
                m_after, _ = compute_mccabe_complexity(a_src)
            except SyntaxError:
                ast_sim = 0.0
                m_before = info.mccabe_total if info else 1
                m_after = m_before

            m_delta = m_after - m_before
            if changed:
                ast_scores.append(ast_sim)
                mccabe_deltas.append(m_delta)
                risk_num += risk_score * (1.0 - ast_sim)
                risk_den += max(0.05, risk_score)

            metrics.append(
                FileReviewMetric(
                    file_path=fpath,
                    changed=changed,
                    rules_applied=list(res.rules_applied) if res else [],
                    patch_count=len(res.patches) if res else 0,
                    ast_preservation=round(ast_sim, 4),
                    mccabe_before=m_before,
                    mccabe_after=m_after,
                    mccabe_delta=m_delta,
                    risk_score=risk_score,
                    wave_index=wave_idx,
                    skipped_false_positives=list(res.skipped_false_positives) if res else [],
                )
            )

        mean_ast = sum(ast_scores) / len(ast_scores) if ast_scores else 1.0
        blast_risk = (risk_num / risk_den) if risk_den > 0 else 0.0
        mean_delta = sum(mccabe_deltas) / len(mccabe_deltas) if mccabe_deltas else 0.0
        complexity_pen = max(0.0, mean_delta)

        z = (
            self.BETA_0
            + self.BETA_PASS * sandbox_after.pass_rate
            + self.BETA_AST * mean_ast
            - self.BETA_RISK * blast_risk
            - self.BETA_RETRY * repair_attempts
            - self.BETA_COMPLEXITY * complexity_pen
        )
        confidence = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

        if not sandbox_after.syntax_valid:
            verdict = "REJECT"
            rationale.append("Syntax validation failed in sandbox pre-flight gate.")
        elif not sandbox_after.passed or sandbox_after.pass_rate < 1.0:
            verdict = "REJECT"
            rationale.append(
                f"Sandbox verification failed ({sandbox_after.tests_passed}/{sandbox_after.tests_run} tests passed)."
            )
        elif mean_ast < 0.70 or confidence < 0.75:
            verdict = "REQUEST_CHANGES"
            rationale.append(
                f"Tests passed, but structural confidence ({confidence:.3f}) or AST similarity ({mean_ast:.3f}) below threshold."
            )
        else:
            verdict = "APPROVE"
            rationale.append(
                f"All {sandbox_after.tests_run} sandbox test(s) passed with AST similarity {mean_ast:.3f} "
                f"and PR confidence {confidence:.3f}."
            )

        if schedule.scc_cycles:
            rationale.append(f"Detected and condensed {len(schedule.scc_cycles)} cyclic SCC(s) into wave DAG.")
        if repair_attempts > 0:
            rationale.append(f"Autonomous self-repair resolved diagnostics in {repair_attempts} iteration(s).")

        return CriticEvaluation(
            verdict=verdict,
            confidence_score=round(confidence, 4),
            mean_ast_preservation=round(mean_ast, 4),
            blast_radius_risk_index=round(blast_risk, 4),
            mean_mccabe_delta=round(mean_delta, 4),
            file_metrics=metrics,
            rationale=rationale,
        )


class PRVerifierAgent:
    """Runs sandbox test suite verification and orchestrates CriticAgent PR review."""

    def __init__(
        self,
        sandbox: Optional[SandboxRunner] = None,
        critic: Optional[CriticAgent] = None,
    ) -> None:
        self.sandbox = sandbox or SandboxRunner()
        self.critic = critic or CriticAgent()

    def verify(
        self,
        files: Dict[str, str],
        test_command: str = "auto",
    ) -> SandboxExecutionResult:
        return self.sandbox.verify_repository(files, test_command=test_command)

    def review(
        self,
        before_files: Dict[str, str],
        after_files: Dict[str, str],
        schedule: MigrationSchedule,
        file_results: Dict[str, FileMigrationResult],
        sandbox_after: SandboxExecutionResult,
        repair_attempts: int = 0,
    ) -> CriticEvaluation:
        return self.critic.evaluate(
            before_files=before_files,
            after_files=after_files,
            schedule=schedule,
            file_results=file_results,
            sandbox_after=sandbox_after,
            repair_attempts=repair_attempts,
        )


class RepoSurgeonOrchestrator:
    """Top-level coordinator connecting Planner, Surgeon, Verifier, SelfRepair, and Critic agents."""

    def __init__(
        self,
        planner: Optional[PlannerAgent] = None,
        surgeon: Optional[SurgeonAgent] = None,
        verifier: Optional[PRVerifierAgent] = None,
        repair_engine: Optional[SelfRepairEngine] = None,
        max_repair_attempts: int = 2,
    ) -> None:
        self.planner = planner or PlannerAgent()
        self.surgeon = surgeon or SurgeonAgent()
        self.verifier = verifier or PRVerifierAgent()
        self.repair_engine = repair_engine or SelfRepairEngine()
        self.max_repair_attempts = max_repair_attempts

    def run(
        self,
        files: Dict[str, str],
        test_command: str = "auto",
        max_workers: int = 3,
        verify_baseline: bool = False,
    ) -> PRMigrationReport:
        t0 = time.perf_counter()
        trace: List[AgentTraceEvent] = []

        def _log(agent: str, phase: str, msg: str) -> None:
            trace.append(
                AgentTraceEvent(
                    agent=agent,
                    phase=phase,
                    message=msg,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            )

        sandbox_before: Optional[SandboxExecutionResult] = None
        if verify_baseline:
            sandbox_before = self.verifier.verify(files, test_command=test_command)
            _log(
                "PRVerifierAgent",
                "baseline_check",
                f"Baseline sandbox passed={sandbox_before.passed} ({sandbox_before.tests_passed}/{sandbox_before.tests_run})",
            )

        # 1. Planning Phase
        schedule = self.planner.plan(files, max_workers=max_workers)
        _log(
            "PlannerAgent",
            "dag_planning",
            f"Scheduled {len(schedule.modules)} module(s) across {len(schedule.waves)} topological wave(s); "
            f"critical_path={schedule.critical_path_length}, scc_cycles={len(schedule.scc_cycles)}",
        )

        # 2. Wave-by-Wave AST Migration Phase
        migrated_files, file_results, wave_logs = self.surgeon.migrate_waves(
            files=files,
            schedule=schedule,
            max_workers=max_workers,
        )
        for wl in wave_logs:
            _log("SurgeonAgent", "wave_patch", wl)

        # 3. Sandbox Verification + Autonomous Self-Repair Loop
        repair_attempts = 0
        repair_actions: List[str] = []
        sandbox_after = self.verifier.verify(migrated_files, test_command=test_command)
        _log(
            "PRVerifierAgent",
            "sandbox_verify",
            f"Backend={sandbox_after.backend} passed={sandbox_after.passed} "
            f"({sandbox_after.tests_passed}/{sandbox_after.tests_run})",
        )

        while not sandbox_after.passed and repair_attempts < self.max_repair_attempts:
            repaired_files, actions = self.repair_engine.repair_from_traceback(migrated_files, sandbox_after)
            if not actions or repaired_files == migrated_files:
                break
            repair_attempts += 1
            migrated_files = repaired_files
            repair_actions.extend(actions)
            _log("SelfRepairEngine", f"repair_attempt_{repair_attempts}", "; ".join(actions))
            sandbox_after = self.verifier.verify(migrated_files, test_command=test_command)
            _log(
                "PRVerifierAgent",
                f"reverify_{repair_attempts}",
                f"passed={sandbox_after.passed} ({sandbox_after.tests_passed}/{sandbox_after.tests_run})",
            )

        # 4. Critic Review & PR Confidence Scoring
        critic = self.verifier.review(
            before_files=files,
            after_files=migrated_files,
            schedule=schedule,
            file_results=file_results,
            sandbox_after=sandbox_after,
            repair_attempts=repair_attempts,
        )
        _log(
            "CriticAgent",
            "pr_verdict",
            f"Verdict={critic.verdict}, confidence={critic.confidence_score:.4f}, "
            f"mean_ast={critic.mean_ast_preservation:.4f}, blast_risk={critic.blast_radius_risk_index:.4f}",
        )

        unified_diffs: Dict[str, str] = {}
        for fp, orig_src in sorted(files.items()):
            final_src = migrated_files.get(fp, orig_src)
            if final_src != orig_src:
                diff_txt = "".join(
                    difflib.unified_diff(
                        orig_src.splitlines(keepends=True),
                        final_src.splitlines(keepends=True),
                        fromfile=f"a/{fp}",
                        tofile=f"b/{fp}",
                    )
                )
                unified_diffs[fp] = diff_txt
                if fp in file_results:
                    file_results[fp].migrated_source = final_src
                    file_results[fp].unified_diff = diff_txt
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return PRMigrationReport(
            verdict=critic.verdict,
            confidence_score=critic.confidence_score,
            schedule=schedule,
            migrated_files=migrated_files,
            file_results=file_results,
            unified_diffs=unified_diffs,
            sandbox_before=sandbox_before,
            sandbox_after=sandbox_after,
            critic=critic,
            repair_attempts=repair_attempts,
            repair_actions=repair_actions,
            total_duration_ms=total_ms,
            trace=trace,
        )
