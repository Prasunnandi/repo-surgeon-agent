"""Cross-module dependency graph, SCC condensation, topological wave planning, and blast-radius risk scoring."""

from __future__ import annotations

import ast
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import networkx as nx
import numpy as np

from src.ast_parser import compute_mccabe_complexity


@dataclass
class ModuleNodeInfo:
    """Static and graph metrics for a single Python source module."""

    module_name: str
    file_path: str
    imports: List[str] = field(default_factory=list)
    exported_symbols: List[str] = field(default_factory=list)
    pydantic_models: List[str] = field(default_factory=list)
    mccabe_total: int = 1
    pagerank_centrality: float = 0.0
    dependent_count: int = 0
    risk_score: float = 0.0
    wave_index: int = 0


@dataclass
class MigrationSchedule:
    """Ordered topological migration waves and parallel worker assignments."""

    waves: List[List[str]]
    worker_assignments: List[Dict[int, List[str]]]
    critical_path_length: int
    scc_cycles: List[List[str]]
    modules: Dict[str, ModuleNodeInfo]


def _path_to_module(file_path: str) -> str:
    norm = file_path.replace("\\", "/").lstrip("./")
    if norm.endswith(".py"):
        norm = norm[:-3]
    parts = [p for p in norm.split("/") if p]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts else "root"


def _extract_module_facts(file_path: str, source: str, known_modules: Set[str]) -> Tuple[List[str], List[str], List[str]]:
    tree = ast.parse(source)
    imports: List[str] = []
    exports: List[str] = []
    pydantic_models: List[str] = []
    current_mod = _path_to_module(file_path)
    current_pkg = current_mod.rsplit(".", 1)[0] if "." in current_mod else ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in known_modules:
                    imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level > 0 and current_pkg:
                pkg_parts = current_pkg.split(".")
                up = max(0, len(pkg_parts) - (node.level - 1))
                prefix = ".".join(pkg_parts[:up])
                full = f"{prefix}.{base}".strip(".") if base else prefix
            else:
                full = base
            if full in known_modules:
                imports.append(full)
            for alias in node.names:
                cand = f"{full}.{alias.name}".strip(".")
                if cand in known_modules:
                    imports.append(cand)
        elif isinstance(node, ast.ClassDef):
            exports.append(node.name)
            for base in node.bases:
                base_name = getattr(base, "id", None) or getattr(base, "attr", None)
                if base_name == "BaseModel":
                    pydantic_models.append(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                exports.append(node.name)

    dedup_imports = sorted(set(m for m in imports if m != current_mod))
    return dedup_imports, sorted(set(exports)), sorted(set(pydantic_models))


class DependencyGraphBuilder:
    """Constructs directed dependency DAG (dependency -> dependent) and risk schedule."""

    def build(self, files: Dict[str, str], max_workers: int = 3) -> MigrationSchedule:
        path_by_mod: Dict[str, str] = {_path_to_module(p): p for p in files}
        known_mods = set(path_by_mod.keys())

        # Edge u -> v means "v imports u", so u must migrate before v.
        graph = nx.DiGraph()
        for mod in sorted(known_mods):
            graph.add_node(mod)

        modules_info: Dict[str, ModuleNodeInfo] = {}
        for fpath, src in sorted(files.items()):
            mod = _path_to_module(fpath)
            imports, exports, p_models = _extract_module_facts(fpath, src, known_mods)
            mccabe_tot, _ = compute_mccabe_complexity(src)
            modules_info[mod] = ModuleNodeInfo(
                module_name=mod,
                file_path=fpath,
                imports=imports,
                exported_symbols=exports,
                pydantic_models=p_models,
                mccabe_total=mccabe_tot,
            )
            for dep in imports:
                graph.add_edge(dep, mod)

        # Detect Strongly Connected Components (Tarjan) and condense cycles.
        sccs = [sorted(c) for c in nx.strongly_connected_components(graph)]
        cycles = [c for c in sccs if len(c) > 1]
        condensation = nx.condensation(graph)

        waves: List[List[str]] = []
        wave_of_mod: Dict[str, int] = {}
        for w_idx, comp_gen in enumerate(nx.topological_generations(condensation)):
            wave_mods: List[str] = []
            for comp_id in sorted(comp_gen):
                members = sorted(condensation.nodes[comp_id]["members"])
                for m in members:
                    wave_of_mod[m] = w_idx
                    wave_mods.append(m)
            waves.append(sorted(wave_mods))

        # Blast radius: PageRank on reversed graph (influence flows from dependents back to dependencies).
        rev_graph = graph.reverse(copy=True)
        pr = nx.pagerank(rev_graph, alpha=0.85) if len(rev_graph) > 0 else {}
        mccabe_vals = np.array([modules_info[m].mccabe_total for m in sorted(modules_info)], dtype=float)
        mu_m = float(np.mean(mccabe_vals)) if len(mccabe_vals) else 1.0
        sd_m = float(np.std(mccabe_vals)) if len(mccabe_vals) and np.std(mccabe_vals) > 1e-9 else 1.0
        n_mods = max(1, len(modules_info))
        max_pr = max(pr.values()) if pr and max(pr.values()) > 0 else 1.0

        for mod, info in modules_info.items():
            descendants = nx.descendants(graph, mod)
            info.dependent_count = len(descendants)
            info.pagerank_centrality = float(pr.get(mod, 0.0))
            info.wave_index = wave_of_mod.get(mod, 0)
            norm_pr = info.pagerank_centrality / max_pr
            norm_dep = info.dependent_count / n_mods
            z_comp = (info.mccabe_total - mu_m) / sd_m
            sigmoid_comp = 1.0 / (1.0 + math.exp(-z_comp))
            info.risk_score = round(0.45 * norm_pr + 0.35 * norm_dep + 0.20 * sigmoid_comp, 4)

        # Assign parallel workers within each wave using Longest-Processing-Time-First (LPT) heuristic.
        worker_assignments: List[Dict[int, List[str]]] = []
        k_workers = max(1, max_workers)
        for wave in waves:
            loads = [0] * k_workers
            buckets: Dict[int, List[str]] = {w: [] for w in range(k_workers)}
            ordered = sorted(wave, key=lambda m: (-modules_info[m].mccabe_total, m))
            for mod in ordered:
                min_w = min(range(k_workers), key=lambda w: (loads[w], w))
                buckets[min_w].append(mod)
                loads[min_w] += modules_info[mod].mccabe_total
            worker_assignments.append({w: items for w, items in buckets.items() if items})

        crit_len = nx.dag_longest_path_length(condensation) + 1 if len(condensation) > 0 else 0
        return MigrationSchedule(
            waves=waves,
            worker_assignments=worker_assignments,
            critical_path_length=crit_len,
            scc_cycles=cycles,
            modules=modules_info,
        )
