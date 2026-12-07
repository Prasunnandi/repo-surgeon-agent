"""Unit tests for the semantic AST rule engine and isolated sandbox runner."""

from __future__ import annotations

import unittest

from src.rules_engine import MigrationRuleEngine
from src.sandbox import SandboxConfig, SandboxRunner


class TestMigrationRuleEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = MigrationRuleEngine(strict_type_guard=True)

    def test_pydantic_v1_full_model_migration(self) -> None:
        src = (
            "from typing import List, Optional\n"
            "from pydantic import BaseModel, validator\n\n"
            "class Account(BaseModel):\n"
            "    email: str\n"
            "    confirm: str\n"
            "    tags: Optional[List[str]] = None\n\n"
            "    @validator('email', pre=True)\n"
            "    def clean_email(cls, v):\n"
            "        return v.strip().lower()\n\n"
            "    @validator('confirm')\n"
            "    def match_email(cls, v, values):\n"
            "        if 'email' in values and v != values['email']:\n"
            "            raise ValueError('mismatch')\n"
            "        return v\n\n"
            "    class Config:\n"
            "        orm_mode = True\n"
            "        allow_population_by_field_name = True\n"
            "        allow_mutation = False\n\n"
            "def roundtrip(raw: dict) -> str:\n"
            "    acc = Account.parse_obj(raw)\n"
            "    _ = acc.dict()\n"
            "    return acc.json()\n"
        )
        res = self.engine.migrate_file("account.py", src)
        self.assertTrue(res.changed)
        self.assertIn("field_validator", res.migrated_source)
        self.assertIn("ConfigDict", res.migrated_source)
        self.assertIn("ValidationInfo", res.migrated_source)
        self.assertIn("@classmethod", res.migrated_source)
        self.assertIn('mode="before"', res.migrated_source)
        self.assertIn("info.data", res.migrated_source)
        self.assertIn("from_attributes=True", res.migrated_source)
        self.assertIn("populate_by_name=True", res.migrated_source)
        self.assertIn("frozen=True", res.migrated_source)
        self.assertIn("list[str] | None", res.migrated_source)
        self.assertIn("Account.model_validate(raw)", res.migrated_source)
        self.assertIn("acc.model_dump()", res.migrated_source)
        self.assertIn("acc.model_dump_json()", res.migrated_source)
        self.assertNotIn("from typing import", res.migrated_source)

    def test_collections_abc_split_and_typing_prune(self) -> None:
        src = (
            "from collections import defaultdict, Mapping, Sequence\n"
            "from typing import Any, Dict, List, Optional\n\n"
            "def f(xs: List[Optional[Dict[str, Any]]]) -> Mapping:\n"
            "    d = defaultdict(int)\n"
            "    assert isinstance(xs, Sequence)\n"
            "    return d\n"
        )
        res = self.engine.migrate_file("mods.py", src)
        self.assertIn("from collections import defaultdict", res.migrated_source)
        self.assertIn("from collections.abc import Mapping, Sequence", res.migrated_source)
        self.assertIn("from typing import Any", res.migrated_source)
        self.assertIn("list[dict[str, Any] | None]", res.migrated_source)

    def test_negative_controls_prevent_false_positives(self) -> None:
        src = (
            "class FakeResponse:\n"
            "    def json(self):\n"
            "        return {'ok': True}\n\n"
            "class AppSettings:\n"
            "    class Config:\n"
            "        DEBUG = True\n\n"
            "def call_api() -> dict:\n"
            "    resp = FakeResponse()\n"
            "    return resp.json()\n"
        )
        res = self.engine.migrate_file("safe.py", src)
        self.assertFalse(res.changed)
        self.assertEqual(res.rules_applied, [])
        self.assertGreaterEqual(len(res.skipped_false_positives), 2)


class TestSandboxRunner(unittest.TestCase):
    def setUp(self) -> None:
        self.sandbox = SandboxRunner(SandboxConfig(timeout_sec=5, prefer_docker=False))

    def test_syntax_gate_rejects_invalid_python(self) -> None:
        res = self.sandbox.verify_repository({"broken.py": "def bad(:\n    pass\n"})
        self.assertFalse(res.syntax_valid)
        self.assertFalse(res.passed)
        self.assertEqual(res.exit_code, 2)
        self.assertTrue(len(res.syntax_errors) >= 1)

    def test_path_traversal_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.sandbox.verify_repository({"../escape.py": "x = 1\n"})

    def test_passing_and_failing_test_suites(self) -> None:
        good_files = {
            "calc.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
            "tests/test_calc.py": (
                "import unittest\nfrom calc import add\n"
                "class T(unittest.TestCase):\n"
                "    def test_add(self): self.assertEqual(add(2, 3), 5)\n"
                "    def test_zero(self): self.assertEqual(add(0, 0), 0)\n"
            ),
        }
        ok = self.sandbox.verify_repository(good_files)
        self.assertTrue(ok.passed)
        self.assertTrue(ok.syntax_valid)
        self.assertEqual(ok.tests_run, 2)
        self.assertEqual(ok.tests_passed, 2)
        self.assertEqual(ok.pass_rate, 1.0)
        self.assertEqual(ok.container_spec["network_mode"], "none")

        bad_files = dict(good_files)
        bad_files["calc.py"] = "def add(a: int, b: int) -> int:\n    return a - b\n"
        fail = self.sandbox.verify_repository(bad_files)
        self.assertFalse(fail.passed)
        self.assertEqual(fail.tests_run, 2)
        self.assertEqual(fail.tests_failed, 1)
        self.assertEqual(fail.pass_rate, 0.5)

    def test_timeout_enforced(self) -> None:
        fast_sbx = SandboxRunner(SandboxConfig(timeout_sec=1, prefer_docker=False))
        hang_files = {
            "tests/test_hang.py": (
                "import time, unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_hang(self):\n"
                "        time.sleep(5)\n"
            )
        }
        res = fast_sbx.verify_repository(hang_files)
        self.assertFalse(res.passed)
        self.assertTrue(res.timed_out)


if __name__ == "__main__":
    unittest.main()
