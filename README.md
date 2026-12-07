# `repo-surgeon-agent` — Autonomous Multi-Agent Code Migrator & PR Verifier

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Tree-sitter AST](https://img.shields.io/badge/AST-Tree--sitter%20S--Expr-2E7D32)
![Docker Sandbox](https://img.shields.io/badge/Sandbox-Docker%20Hardened-2496ED?logo=docker&logoColor=white)
![Benchmarks](https://img.shields.io/badge/Benchmarks-52%2F52%20Passed-16A34A)

An autonomous multi-agent codebase migration and pull-request verification engine. Given a multi-file Python repository, `repo-surgeon-agent` constructs a cross-module import dependency graph, condenses cyclic Strongly Connected Components (SCCs) via Tarjan's algorithm, executes surgical UTF-8 byte-span AST rewrites across topological waves in parallel, verifies behavioral equivalence in an isolated sandbox (Docker container or ephemeral subprocess), autonomously self-repairs tracebacks, and emits a quantitative PR approval verdict.

---

## Architecture Overview

```text
+-----------------------------------------------------------------------------+
|                        FastAPI Service (src/api.py)                         |
|   GET /health   GET /rules   POST /plan   POST /migrate   POST /verify      |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                  RepoSurgeonOrchestrator (src/agents.py)                    |
|                                                                             |
|  1. PlannerAgent (src/dep_graph.py)                                         |
|     - Parses AST imports & BaseModel exports across all repo modules        |
|     - Tarjan SCC condensation -> Topological wave DAG                       |
|     - Reversed-graph PageRank blast-radius risk + LPT worker scheduling     |
|                                       |                                     |
|                                       v                                     |
|  2. SurgeonAgent (src/rules_engine.py + src/ast_parser.py)                  |
|     - Executes Wave 0 -> Wave 1 -> ... -> Wave K via ThreadPoolExecutor     |
|     - Propagates discovered BaseModel symbols across waves                  |
|     - Evaluates queries/python_migrations.scm S-expressions + type guards   |
|     - Applies non-overlapping UTF-8 BytePatches in descending byte order    |
|                                       |                                     |
|                                       v                                     |
|  3. PRVerifierAgent & SandboxRunner (src/sandbox.py)                        |
|     - AST syntax gate -> Isolated Docker (--network=none, read_only,        |
|       cap_drop=ALL) or ephemeral subprocess test execution                  |
|     - On failure: SelfRepairEngine parses tracebacks -> targeted re-patch   |
|                                       |                                     |
|                                       v                                     |
|  4. CriticAgent (src/agents.py)                                             |
|     - Computes AST cosine similarity S_AST, McCabe delta, blast-radius risk |
|     - Computes logistic PR acceptance confidence C_PR -> APPROVE / REJECT   |
+-----------------------------------------------------------------------------+
```

---

## Core Migration Rules (`queries/python_migrations.scm`)

All syntactic targets are queried using Tree-sitter compatible S-expressions (`SExprQuery`) backed by deterministic byte-span tracking and intra-module type/scope guards (`_PydanticScopeAnalyzer`):

| Rule ID | Target Pattern | Migration Transform | Semantic Guard |
| :--- | :--- | :--- | :--- |
| `pydantic_v1_dict_to_model_dump` | `obj.dict(...)` | `obj.model_dump(...)` | Skips non-Pydantic classes & plain dicts |
| `pydantic_v1_parse_obj_to_model_validate` | `Model.parse_obj(...)` | `Model.model_validate(...)` | Tracks local + cross-wave `BaseModel`s |
| `pydantic_v1_json_to_model_dump_json` | `obj.json(...)` | `obj.model_dump_json(...)` | Skips HTTP clients (`requests`/`httpx`/`resp.json()`) |
| `legacy_typing_import` | `from typing import List, Dict, ...` | PEP 585 (`list[...]`) & PEP 604 (`X \| None`) | Handles nested generics & string forward refs |
| `collections_abc_import` | `from collections import Mapping, ...` | Splits ABCs to `collections.abc` | Preserves `defaultdict`, `Counter`, `deque` |
| `deprecated_unittest_assertions` | `self.assertEquals(...)`, etc. | `self.assertEqual(...)`, `assertRegex`, etc. | Covers all 6 deprecated `unittest` methods |
| `pydantic_v1_validator_decorator` | `@validator(..., pre=True)` | `@field_validator(..., mode="before") + @classmethod` | Rewrites `values` param to `info: ValidationInfo` & `info.data` |
| `pydantic_v1_inner_config_class` | `class Config:` inside `BaseModel` | `model_config = ConfigDict(...)` | Skips non-`BaseModel` `Config` classes |

---

## Mathematical Formulations

### 1. Blast-Radius Risk Scoring (`src/dep_graph.py`)
Let $G = (V, E)$ be the module dependency graph where directed edge $(u, v) \in E$ indicates module $v$ imports $u$ ($u$ must migrate before $v$). Influence flows backwards along $G^{\top}$ from downstream dependents to foundational modules. Each module $v \in V$ receives a composite blast-radius risk score:

$$\text{risk}(v) = 0.45 \cdot \frac{\text{PR}_{\text{rev}}(v)}{\max_{u \in V} \text{PR}_{\text{rev}}(u)} + 0.35 \cdot \frac{|\text{desc}_G(v)|}{|V|} + 0.20 \cdot \sigma\left(\frac{M(v) - \mu_M}{\sigma_M}\right)$$

where $\text{PR}_{\text{rev}}(v)$ is PageRank on $G^{\top}$ ($\alpha = 0.85$), $|\text{desc}_G(v)|$ is the transitive dependent count, $M(v)$ is total McCabe cyclomatic complexity, and $\sigma(z) = (1 + e^{-z})^{-1}$.

### 2. SCC Condensation & LPT Wave Scheduling
Tarjan's algorithm partitions $G$ into Strongly Connected Components (SCCs), condensing cyclic modules into a DAG whose topological generations define migration waves $W_0, W_1, \dots, W_{L-1}$ ($L$ = critical path length). Within each wave $W_t$, modules are assigned across $K$ parallel workers using Longest-Processing-Time-First (LPT) scheduling weighted by $M(v)$.

### 3. Structural Preservation & PR Confidence (`src/ast_parser.py`, `src/agents.py`)
Given AST node-kind frequency vectors $\mathbf{h}_{\text{before}}, \mathbf{h}_{\text{after}}$ for each modified file $f \in \mathcal{P}$:

$$S_{\text{AST}}(f) = \frac{\mathbf{h}_{\text{before}}(f) \cdot \mathbf{h}_{\text{after}}(f)}{\|\mathbf{h}_{\text{before}}(f)\|_2 \, \|\mathbf{h}_{\text{after}}(f)\|_2} \in [0, 1]$$

The aggregate blast-radius weighted divergence index is:

$$R_{\text{PR}} = \frac{\sum_{f \in \mathcal{P}} \text{risk}(f)\,\bigl(1 - S_{\text{AST}}(f)\bigr)}{\sum_{f \in \mathcal{P}} \max\bigl(0.05,\, \text{risk}(f)\bigr)}$$

`CriticAgent` computes the calibrated logistic PR acceptance confidence score:

$$C_{\text{PR}} = \sigma\Big(-1.80 + 3.20 \cdot \text{pass\_rate} + 1.60 \cdot \bar{S}_{\text{AST}} - 2.00 \cdot R_{\text{PR}} - 0.25 \cdot k_{\text{repair}} - 0.15 \cdot \max\bigl(0, \overline{\Delta M}\bigr)\Big)$$

A PR receives `APPROVE` if and only if syntax validation passes, `sandbox_after.passed` with `pass_rate == 1.0`, $\bar{S}_{\text{AST}} \ge 0.70$, and $C_{\text{PR}} \ge 0.75$.

---

## Benchmark Suite (`data/migration_benchmarks.json`)

The repository ships with **52 executable migration benchmark repositories** spanning single-module, multi-wave DAG, cyclic SCC, UTF-8 multibyte patching, and negative-control trap fixtures:

| Category | Cases | Passed | Pass Rate | Mean Confidence |
| :--- | :---: | :---: | :---: | :---: |
| `pydantic_v1_to_v2` | 12 | 12 | 100.0% | 0.9493 |
| `typing_pep585_pep604` | 10 | 10 | 100.0% | 0.9489 |
| `collections_abc_310` | 8 | 8 | 100.0% | 0.9520 |
| `unittest_modernization` | 8 | 8 | 100.0% | 0.9525 |
| `multi_module_repos` | 9 | 9 | 100.0% | 0.9520 |
| `negative_control_guards` | 5 | 5 | 100.0% | 0.9526 |
| **Total** | **52** | **52** | **100.0%** | **0.9509** |

Aggregate verified metrics: `pass@1 = 100.0%`, `negative_control_clean_rate = 100.0%`, `mean_ast_preservation = 0.9909`, `mean_wave_speedup = 1.0192x`.

---

## Quickstart

### 1. Run Unit & Integration Tests
```bash
python -m unittest discover -s tests -v
```

### 2. Run the 52-Case Benchmark CLI
```bash
python -m src.cli benchmark
python -m src.cli benchmark --category multi_module_repos --json
```

### 3. Plan or Migrate a Local Repository
```bash
python -m src.cli plan path/to/target_repo --workers 4
python -m src.cli migrate path/to/target_repo --workers 4
```

### 4. Start the FastAPI Server
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### 5. Docker Compose Deployment (with Hardened Socket Proxy)
```bash
docker compose up --build
```

---

## Project Structure

```text
repo-surgeon-agent/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── queries/
│   └── python_migrations.scm     # 8 Tree-sitter S-expression migration rules
├── data/
│   └── migration_benchmarks.json # 52 executable benchmark cases across 6 categories
├── src/
│   ├── __init__.py
│   ├── ast_parser.py             # SyntaxNode builder, SExprQuery, BytePatch, McCabe, S_AST
│   ├── dep_graph.py              # Tarjan SCC, topological waves, PageRank risk, LPT scheduler
│   ├── rules_engine.py           # Semantic type guards + all 8 AST patch synthesizers
│   ├── sandbox.py                # Docker SDK & isolated subprocess verifier
│   ├── agents.py                 # PlannerAgent, SurgeonAgent, SelfRepairEngine, CriticAgent, PRVerifierAgent
│   ├── benchmark.py              # Benchmark harness & category metrics
│   ├── api.py                    # FastAPI REST endpoints (/health, /rules, /plan, /migrate, /verify, /benchmarks)
│   └── cli.py                    # CLI entrypoint (`plan`, `migrate`, `benchmark`)
└── tests/
    ├── test_ast_and_graph.py
    ├── test_rules_and_sandbox.py
    └── test_agents_api_and_benchmarks.py
```
