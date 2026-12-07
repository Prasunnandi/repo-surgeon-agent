"""Integration tests for multi-agent orchestration, self-repair, FastAPI endpoints, and benchmarks."""

from __future__ import annotations

import unittest

from fastapi.testclient import TestClient

from src.agents import RepoSurgeonOrchestrator, SelfRepairEngine
from src.api import app
from src.benchmark import run_benchmark_suite
from src.sandbox import SandboxExecutionResult


class TestMultiAgentOrchestratorAndRepair(unittest.TestCase):
    def test_multi_wave_migration_and_pr_approval(self) -> None:
        files = {
            "schemas.py": (
                "from typing import List\n"
                "from pydantic import BaseModel, validator\n\n"
                "class Order(BaseModel):\n"
                "    tags: List[str]\n"
                "    @validator('tags', pre=True)\n"
                "    def norm(cls, v):\n"
                "        return [x.strip() for x in v]\n"
                "    class Config:\n"
                "        orm_mode = True\n"
            ),
            "service.py": (
                "from schemas import Order\n\n"
                "def dump_order(raw: dict) -> dict:\n"
                "    obj = Order.parse_obj(raw)\n"
                "    return obj.dict()\n"
            ),
            "tests/test_service.py": (
                "import unittest, warnings\n"
                "from service import dump_order\n\n"
                "class TestOrderService(unittest.TestCase):\n"
                "    def test_dump(self):\n"
                "        with warnings.catch_warnings(record=True) as w:\n"
                "            warnings.simplefilter('always')\n"
                "            out = dump_order({'tags': [' a ', ' b ']})\n"
                "            self.assertEquals(out, {'tags': ['a', 'b']})\n"
                "            pyd = [x for x in w if 'Pydantic' in type(x.message).__name__]\n"
                "            self.assertEqual(len(pyd), 0)\n"
            ),
        }
        report = RepoSurgeonOrchestrator().run(files, max_workers=2, verify_baseline=False)
        self.assertEqual(report.verdict, "APPROVE")
        self.assertGreaterEqual(report.confidence_score, 0.85)
        self.assertGreater(report.critic.mean_ast_preservation, 0.80)
        self.assertTrue(report.sandbox_after.passed)
        self.assertEqual(len(report.schedule.waves), 3)
        self.assertGreaterEqual(len(report.trace), 4)

    def test_self_repair_engine_heals_missing_import_and_false_positive_attr(self) -> None:
        repair = SelfRepairEngine()
        broken_files = {
            "app.py": (
                "from pydantic import BaseModel\n\n"
                "class Cfg(BaseModel):\n"
                "    x: int\n"
                "    model_config = ConfigDict(frozen=True)\n"
            ),
            "client.py": (
                "def fetch(d: dict) -> dict:\n"
                "    return d.model_dump()\n"
            ),
        }
        tb_import = SandboxExecutionResult(
            backend="local_ephemeral_subprocess",
            passed=False,
            exit_code=1,
            syntax_valid=True,
            stderr='File "/tmp/app.py", line 5, in Cfg\nNameError: name \'ConfigDict\' is not defined\n',
        )
        repaired_1, acts_1 = repair.repair_from_traceback(broken_files, tb_import)
        self.assertIn("ConfigDict", repaired_1["app.py"].splitlines()[0])
        self.assertEqual(len(acts_1), 1)

        tb_attr = SandboxExecutionResult(
            backend="local_ephemeral_subprocess",
            passed=False,
            exit_code=1,
            syntax_valid=True,
            stderr='File "/tmp/client.py", line 2, in fetch\nAttributeError: \'dict\' object has no attribute \'model_dump\'\n',
        )
        repaired_2, acts_2 = repair.repair_from_traceback(repaired_1, tb_attr)
        self.assertIn("return d.dict()", repaired_2["client.py"])
        self.assertEqual(len(acts_2), 1)


class TestFastAPIService(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_health_and_rules(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["loaded_rules"], 8)

        rr = self.client.get("/rules")
        self.assertEqual(rr.status_code, 200)
        self.assertEqual(len(rr.json()), 8)

    def test_plan_migrate_and_verify_endpoints(self) -> None:
        files = {
            "models.py": (
                "from typing import Optional\n"
                "from pydantic import BaseModel\n\n"
                "class Item(BaseModel):\n"
                "    name: str\n"
                "    tag: Optional[str] = None\n"
            ),
            "tests/test_models.py": (
                "import unittest\n"
                "from models import Item\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_item(self):\n"
                "        it = Item.parse_obj({'name': 'gear'})\n"
                "        self.assertEquals(it.dict(), {'name': 'gear', 'tag': None})\n"
            ),
        }
        plan_resp = self.client.post("/plan", json={"files": files, "max_workers": 2})
        self.assertEqual(plan_resp.status_code, 200)
        self.assertEqual(plan_resp.json()["critical_path_length"], 2)

        mig_resp = self.client.post("/migrate", json={"files": files, "max_workers": 2})
        self.assertEqual(mig_resp.status_code, 200)
        mdata = mig_resp.json()
        self.assertEqual(mdata["verdict"], "APPROVE")
        self.assertTrue(mdata["sandbox_after"]["passed"])
        self.assertIn("str | None", mdata["migrated_files"]["models.py"])

        ver_resp = self.client.post(
            "/verify",
            json={"before_files": files, "after_files": mdata["migrated_files"]},
        )
        self.assertEqual(ver_resp.status_code, 200)
        self.assertEqual(ver_resp.json()["verdict"], "APPROVE")

    def test_benchmarks_endpoint_metadata_and_slice(self) -> None:
        meta = self.client.get("/benchmarks").json()
        self.assertEqual(meta["total_cases"], 52)
        slice_res = self.client.get("/benchmarks?run=true&limit=5").json()
        self.assertEqual(slice_res["total_cases"], 5)
        self.assertEqual(slice_res["pass_rate"], 1.0)


class TestBenchmarkSuite(unittest.TestCase):
    def test_full_52_case_benchmark_suite(self) -> None:
        summary = run_benchmark_suite(max_workers=3)
        self.assertEqual(summary.total_cases, 52)
        self.assertEqual(summary.passed_cases, 52, f"Failures: {[o for o in summary.outcomes if not o.passed]}")
        self.assertEqual(summary.pass_rate, 1.0)
        self.assertEqual(summary.negative_control_clean_rate, 1.0)
        self.assertGreaterEqual(summary.mean_confidence, 0.85)
        self.assertGreaterEqual(summary.mean_ast_preservation, 0.80)


if __name__ == "__main__":
    unittest.main()
