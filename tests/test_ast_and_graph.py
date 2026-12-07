"""Unit and invariant tests for AST parsing, S-expression queries, byte patching, and dependency graph scheduling."""

from __future__ import annotations

import unittest
from pathlib import Path

from src.ast_parser import (
    BytePatch,
    PatchConflictError,
    PythonSyntaxTree,
    apply_byte_patches,
    compute_ast_preservation_score,
    compute_mccabe_complexity,
    load_scm_rules,
)
from src.dep_graph import DependencyGraphBuilder

SCM_PATH = Path(__file__).resolve().parent.parent / "queries" / "python_migrations.scm"


class TestAstParserAndQueries(unittest.TestCase):
    def test_load_all_eight_scm_rules(self) -> None:
        rules = load_scm_rules(SCM_PATH.read_text(encoding="utf-8"))
        expected = {
            "pydantic_v1_dict_to_model_dump",
            "pydantic_v1_parse_obj_to_model_validate",
            "pydantic_v1_json_to_model_dump_json",
            "legacy_typing_import",
            "collections_abc_import",
            "deprecated_unittest_assertions",
            "pydantic_v1_validator_decorator",
            "pydantic_v1_inner_config_class",
        }
        self.assertEqual(set(rules.keys()), expected)

    def test_sexpr_captures_on_python_syntax_tree(self) -> None:
        src = (
            "from typing import List\n"
            "from collections import Mapping\n"
            "from pydantic import BaseModel, validator\n\n"
            "class User(BaseModel):\n"
            "    tags: List[str]\n"
            "    @validator('tags')\n"
            "    def check_tags(cls, v):\n"
            "        return v\n"
            "    class Config:\n"
            "        orm_mode = True\n\n"
            "def ser(u: User) -> str:\n"
            "    _ = u.dict()\n"
            "    _ = User.parse_obj({'tags': ['a']})\n"
            "    return u.json()\n"
        )
        tree = PythonSyntaxTree(src)
        rules = load_scm_rules(SCM_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(rules["legacy_typing_import"].captures(tree.root)), 1)
        self.assertEqual(len(rules["collections_abc_import"].captures(tree.root)), 1)
        self.assertEqual(len(rules["pydantic_v1_validator_decorator"].captures(tree.root)), 1)
        self.assertEqual(len(rules["pydantic_v1_inner_config_class"].captures(tree.root)), 1)
        self.assertGreaterEqual(len(rules["pydantic_v1_dict_to_model_dump"].captures(tree.root)), 1)
        self.assertGreaterEqual(len(rules["pydantic_v1_parse_obj_to_model_validate"].captures(tree.root)), 1)
        self.assertGreaterEqual(len(rules["pydantic_v1_json_to_model_dump_json"].captures(tree.root)), 1)

    def test_byte_patch_utf8_and_conflict_guard(self) -> None:
        src = "# café — μs\nx = obj.dict()\ny = obj.json()\n"
        b = src.encode("utf-8")
        d_idx = b.index(b"dict")
        j_idx = b.index(b"json")
        patched = apply_byte_patches(
            src,
            [
                BytePatch(d_idx, d_idx + 4, "model_dump", "r1"),
                BytePatch(j_idx, j_idx + 4, "model_dump_json", "r3"),
            ],
        )
        self.assertIn("obj.model_dump()", patched)
        self.assertIn("obj.model_dump_json()", patched)
        self.assertIn("# café — μs", patched)

        with self.assertRaises(PatchConflictError):
            apply_byte_patches(
                src,
                [
                    BytePatch(d_idx - 2, d_idx + 4, "a", "r1"),
                    BytePatch(d_idx, d_idx + 6, "b", "r2"),
                ],
            )

    def test_mccabe_and_ast_preservation_metrics(self) -> None:
        src1 = (
            "def classify(x: int) -> str:\n"
            "    if x > 10 and x < 20:\n"
            "        return 'mid'\n"
            "    elif x <= 10:\n"
            "        return 'low'\n"
            "    return 'high'\n"
        )
        total, per_fn = compute_mccabe_complexity(src1)
        self.assertEqual(per_fn["classify"], 4)
        self.assertEqual(total, 4)

        self.assertAlmostEqual(compute_ast_preservation_score(src1, src1), 1.0, places=6)
        src2 = "def classify(x: int) -> str:\n    return 'flat'\n"
        sim = compute_ast_preservation_score(src1, src2)
        self.assertGreaterEqual(sim, 0.0)
        self.assertLess(sim, 1.0)


class TestDependencyGraphBuilder(unittest.TestCase):
    def test_topological_waves_and_blast_radius(self) -> None:
        files = {
            "core.py": "from pydantic import BaseModel\nclass Core(BaseModel):\n    x: int\n",
            "left.py": "from core import Core\ndef f(c: Core):\n    if c.x > 0:\n        return c.x\n    return 0\n",
            "right.py": "from core import Core\ndef g(c: Core):\n    return c.x + 1\n",
            "api.py": "from left import f\nfrom right import g\ndef handle(c):\n    return f(c) + g(c)\n",
        }
        sched = DependencyGraphBuilder().build(files, max_workers=2)
        self.assertEqual(sched.scc_cycles, [])
        self.assertEqual(sched.critical_path_length, 3)
        self.assertEqual(sched.waves[0], ["core"])
        self.assertEqual(set(sched.waves[1]), {"left", "right"})
        self.assertEqual(sched.waves[2], ["api"])
        # Core has 3 transitive dependents (left, right, api) -> strictly highest blast radius
        self.assertEqual(sched.modules["core"].dependent_count, 3)
        self.assertGreater(sched.modules["core"].risk_score, sched.modules["api"].risk_score)
        self.assertGreater(sched.modules["core"].pagerank_centrality, sched.modules["api"].pagerank_centrality)
        # Wave 1 has 2 modules assigned across 2 workers
        self.assertEqual(len(sched.worker_assignments[1]), 2)

    def test_tarjan_scc_cycle_condensation(self) -> None:
        files = {
            "a.py": "import b\ndef fa(): return b.fb()\n",
            "b.py": "import a\ndef fb(): return 1\n",
            "main.py": "import a\ndef run(): return a.fa()\n",
        }
        sched = DependencyGraphBuilder().build(files, max_workers=2)
        self.assertEqual(len(sched.scc_cycles), 1)
        self.assertEqual(sched.scc_cycles[0], ["a", "b"])
        self.assertEqual(sched.waves[0], ["a", "b"])
        self.assertEqual(sched.waves[1], ["main"])


if __name__ == "__main__":
    unittest.main()
