"""Offline unit tests for comparison baselines, evaluation, and dataset adapters."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "method") not in sys.path:
    sys.path.insert(0, str(ROOT / "method"))
if str(ROOT / "baselines") not in sys.path:
    sys.path.insert(0, str(ROOT / "baselines"))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


method_run = _load_module("method_run", ROOT / "method/run.py")
baseline_run = _load_module("baseline_run", ROOT / "baselines/run.py")
from finfund.data import load as load_method_data  # noqa: E402
from finfund.pipeline import Pipeline  # noqa: E402

from baselines.methods.common import BASELINE_METHODS, middle_truncate  # noqa: E402
from evaluation.metrics import (  # noqa: E402
    score_finqa,
    score_multifieldqa_zh,
    score_tatqa,
    score_university,
)
from evaluation.paired_stats import (  # noqa: E402
    build_cluster_map,
    cluster_paired_test,
    compare_scored_files,
    exact_mcnemar,
    holm_correction,
)
from evaluation.score import evaluate_predictions, load_golds  # noqa: E402


class DummyCodec:
    def count(self, text):
        return len(text)

    def offsets(self, text):
        return [(i, i + 1) for i in range(len(text))]


class DummyRanker:
    def score(self, query, texts):
        return [float(len(texts) - i) for i in range(len(texts))]


class FakeMethodClient:
    def __init__(self, responses):
        self.responses = dict(responses)
        self.stages = []

    def complete(self, stage, instruction, payload):
        del instruction, payload
        self.stages.append(stage)
        value = self.responses[stage]
        if callable(value):
            return value(self.stages)
        return json.dumps(value, ensure_ascii=False)


class FakeBaselineClient:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def complete(self, stage, system, user, max_tokens=None, json_mode=True):
        del system, max_tokens, json_mode
        self.calls.append({"stage": stage})
        return self.handler(stage, user)


class FakeEmbedder:
    def embed(self, texts):
        vectors = []
        for text in texts:
            s = str(text)
            vectors.append(
                [
                    float(sum(ord(c) for c in s[:16]) % 97 + 1),
                    float(len(s) % 53 + 1),
                    1.0,
                ]
            )
        return vectors


class ExtensionTests(unittest.TestCase):
    def test_multifieldqa_loading_and_gold_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mfqa.jsonl"
            row = {
                "_id": "mf-001",
                "input": "测试问题是什么？",
                "context": "第一段正文。第二段包含条件：但须经审批。",
                "answers": ["GOLD_SECRET_ANSWER"],
            }
            path.write_text(
                json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            items = load_method_data("multifieldqa_zh", path)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["id"], "mf-001")
            self.assertNotIn(
                "GOLD_SECRET_ANSWER", json.dumps(items, ensure_ascii=False)
            )

    def test_method_orthogonal_modules_and_repair(self):
        codec = DummyCodec()
        ranker = DummyRanker()
        item_finqa = {
            "id": "fq-1",
            "question": "What is revenue?",
            "sources": [
                {"id": "S0", "title": "", "text": "Revenue is 120.", "location": {}}
            ],
        }
        # E=False, B=False, S=True: skips needs/binding, STILL executes dataflow program
        c0 = FakeMethodClient({"solve": {"program": "answer = 120"}})
        out0 = Pipeline(
            c0, codec, reranker=None, modules={"E": False, "B": False, "S": True}
        ).answer("finqa", item_finqa)
        self.assertEqual(out0["status"], "executed")
        self.assertEqual(out0["answer"], "120")
        self.assertEqual(c0.stages, ["solve"])

        # E=True, B=True, S=False: runs needs/binding, skips executor -> direct solve
        c_nos = FakeMethodClient(
            {
                "needs": {"slots": ["revenue"], "conditions": []},
                "binding": {"sources": ["S0"]},
                "solve": {"answer": "120"},
            }
        )
        out_nos = Pipeline(
            c_nos, codec, reranker=ranker, modules={"E": True, "B": True, "S": False}
        ).answer("finqa", item_finqa)
        self.assertEqual(out_nos["status"], "answered")
        self.assertEqual(out_nos["answer"], "120")
        self.assertEqual(c_nos.stages, ["needs", "binding", "solve"])

        # S=True repair on invalid numeric plan
        c1 = FakeMethodClient(
            {
                "needs": {"slots": ["revenue"], "conditions": []},
                "binding": {"sources": ["S0"]},
                "solve": {"program": "answer = 9999"},
                "repair_solve": {"program": "answer = 120"},
            }
        )
        out1 = Pipeline(
            c1, codec, reranker=ranker, modules={"E": True, "B": True, "S": True}
        ).answer("finqa", item_finqa)
        self.assertEqual(out1["status"], "executed")
        self.assertEqual(out1["answer"], "120")
        self.assertIn("repair_solve", c1.stages)

        # Source-constrained Chinese QA on multifieldqa_zh (unified direct solve)
        item_mf = {
            "id": "mf-1",
            "question": "报销上限是多少？",
            "sources": [
                {
                    "id": "D0",
                    "title": "制度",
                    "text": "普通差旅上限400元。\n但一线城市为600元。",
                    "location": {},
                }
            ],
        }
        c2 = FakeMethodClient(
            {
                "needs": {"slots": ["上限"], "conditions": ["一线城市"]},
                "binding": {"sources": ["S0"]},
                "solve": {"answer": "普通差旅上限400元，但一线城市为600元。"},
            }
        )
        out2 = Pipeline(
            c2, codec, reranker=ranker, modules={"E": True, "B": True, "S": True}
        ).answer("multifieldqa_zh", item_mf)
        self.assertEqual(out2["status"], "answered")
        self.assertEqual(c2.stages, ["needs", "binding", "solve"])
        self.assertIn("一线城市", out2["answer"])

    def test_method_cli_dry_run_with_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "cfg.json"
            cfg = json.loads(
                (ROOT / "method/config.example.json").read_text(encoding="utf-8")
            )
            cfg["dataset"] = "university"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            rc = method_run.main(
                ["--config", str(cfg_path), "--modules", "B,S", "--dry-run"]
            )
            self.assertEqual(rc, 0)

    def test_all_nine_baselines_execute_offline(self):
        codec = DummyCodec()
        embedder = FakeEmbedder()
        item = {
            "id": "item-1",
            "question": "What is revenue?",
            "sources": [
                {
                    "id": "S0",
                    "title": "Table",
                    "text": "Revenue in 2025 is 120 million. Expenses are 80 million.",
                    "location": {},
                }
            ],
        }
        runtime = {"chunk_tokens": 30, "dos_chunk_tokens": 20, "evidence_tokens": 500}

        def handler(stage, user):
            del user
            if stage.startswith("card_"):
                return json.dumps(
                    {"claim_role": "revenue", "strength_score": 0.9, "summary": "rev"}
                )
            if stage == "query_intent":
                return json.dumps({"target_role": "revenue", "scope": "2025"})
            if stage == "listwise_rerank":
                return json.dumps({"ranked_ids": ["C0000"]})
            if stage.endswith("_expansion"):
                return json.dumps({"expanded_query": "2025 revenue"})
            if stage.endswith("_solving"):
                return json.dumps({"reasoning": "From C0000", "answer": "120"})
            if stage.endswith("_evaluation"):
                return json.dumps({"complete": True, "feedback": "NONE"})
            if stage.startswith("extract_"):
                return json.dumps(
                    {
                        "entities": [
                            {
                                "name": "Revenue",
                                "type": "METRIC",
                                "description": "120 million",
                            }
                        ],
                        "relations": [
                            {
                                "source": "Revenue",
                                "target": "2025",
                                "description": "reported",
                            }
                        ],
                    }
                )
            if stage == "keywords":
                return json.dumps({"high_level": ["revenue"], "low_level": ["2025"]})
            return json.dumps({"answer": "120"})

        self.assertEqual(len(BASELINE_METHODS), 9)
        for method in BASELINE_METHODS:
            if method == "pot":
                client = FakeBaselineClient(
                    lambda stage, user: (
                        "```python\nrevenue = 120\nanswer = revenue\n```"
                    )
                )
            else:
                client = FakeBaselineClient(handler)
            res = baseline_run.execute_item(
                method, "finqa", item, client, codec, runtime, embedder=embedder
            )
            self.assertEqual(res["method"], method)
            self.assertEqual(res["status"], "answered")
            self.assertEqual(res["answer"], "120")

        # PoT TAT-QA scale and invalid code handling
        pot_tatqa_client = FakeBaselineClient(
            lambda stage, user: (
                '```python\nanswer = (120 - 100) / 100 * 100\nscale = "percent"\n```'
            )
        )
        tatqa_res = baseline_run.execute_item(
            "pot", "tatqa", item, pot_tatqa_client, codec, runtime
        )
        self.assertEqual(tatqa_res["status"], "answered")
        self.assertEqual(tatqa_res["answer"], "20.0")
        self.assertEqual(tatqa_res["scale"], "percent")

        pot_bad_client = FakeBaselineClient(
            lambda stage, user: "```python\nimport os\nanswer = 1\n```"
        )
        bad_res = baseline_run.execute_item(
            "pot", "finqa", item, pot_bad_client, codec, runtime
        )
        self.assertEqual(bad_res["status"], "invalid_plan")

        truncated = middle_truncate("A" * 200, codec, 50)
        self.assertLessEqual(len(truncated), 60)
        self.assertIn("...", truncated)

    def test_baseline_cli_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "base_cfg.json"
            cfg = json.loads(
                (ROOT / "baselines/config.example.json").read_text(encoding="utf-8")
            )
            cfg["dataset"] = "university"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            with patch("socket.socket.connect", side_effect=RuntimeError("offline")):
                rc = baseline_run.main(
                    ["--config", str(cfg_path), "--method", "fincards", "--dry-run"]
                )
            self.assertEqual(rc, 0)

    def test_unified_metrics_and_cluster_paired_stats(self):
        # FinQA unified EM / tolerant
        self.assertEqual(score_finqa("0.123456", 0.12346)["em"], 1.0)
        self.assertEqual(score_finqa("yes", "yes")["em"], 1.0)
        self.assertEqual(score_finqa("unknown", 10.0)["em"], 0.0)

        # TAT-QA EM / F1 / scale
        gold_tq = {
            "uid": "tq-1",
            "answer": ["Alpha", "Beta"],
            "answer_type": "multi-span",
            "scale": "",
        }
        self.assertEqual(score_tatqa(["Alpha", "Beta"], "", gold_tq)["em"], 1.0)
        self.assertEqual(
            score_tatqa(["Alpha", "Beta"], "million", gold_tq)["scale"], 0.0
        )
        self.assertEqual(score_tatqa(["Alpha", "Beta"], "million", gold_tq)["f1"], 0.0)

        # University & MultiFieldQA-zh unified EM / Char-F1 / QA-F1-zh
        u_score = score_university("400元。", "400元")
        self.assertEqual(u_score["em"], 1.0)
        self.assertEqual(u_score["char_f1"], 1.0)
        mf_score = score_multifieldqa_zh("普通城市450元", ["450元", "一般城市450元"])
        self.assertGreater(mf_score["qa_f1_zh"], 0.5)

        # University cluster map
        clusters = build_cluster_map("university")
        self.assertEqual(len(clusters), 349)
        self.assertEqual(len(set(clusters.values())), 39)

        # Holm & McNemar & cluster paired test
        self.assertEqual(holm_correction([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
        self.assertLess(exact_mcnemar(20, 2), 0.001)
        stat = cluster_paired_test(
            [1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ["c1", "c1", "c2", "c2", "c3", "c3"],
            bootstrap_replicates=200,
            permutation_replicates=200,
            seed=42,
        )
        self.assertEqual(stat["clusters"], 3)
        self.assertGreater(stat["delta_pp"], 0.0)

        # End-to-end score + compare_scored_files on synthetic FinQA
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "finqa.json"
            finqa_rows = [
                {
                    "id": f"C{i // 2}/2025/p{i}",
                    "pre_text": [],
                    "table": [],
                    "post_text": [],
                    "qa": {"question": "Q", "exe_ans": 10.0},
                }
                for i in range(6)
            ]
            data_path.write_text(json.dumps(finqa_rows), encoding="utf-8")
            golds = load_golds("finqa", data_path)
            ours_preds = [
                {"id": r["id"], "status": "executed", "answer": "10.0"}
                for r in finqa_rows
            ]
            ctrl_preds = [
                {
                    "id": r["id"],
                    "status": "answered",
                    "answer": "10.0" if idx == 0 else "0.0",
                }
                for idx, r in enumerate(finqa_rows)
            ]
            ours_scored = Path(tmp) / "ours.json"
            ctrl_scored = Path(tmp) / "ctrl.json"
            ours_scored.write_text(
                json.dumps(evaluate_predictions("finqa", ours_preds, golds)),
                encoding="utf-8",
            )
            ctrl_scored.write_text(
                json.dumps(evaluate_predictions("finqa", ctrl_preds, golds)),
                encoding="utf-8",
            )
            res = compare_scored_files(
                [
                    {
                        "key": "finqa_test",
                        "dataset": "finqa",
                        "data_path": str(data_path),
                        "metric": "em",
                        "ours_scored": str(ours_scored),
                        "control_scored": str(ctrl_scored),
                    }
                ],
                bootstrap_replicates=200,
                permutation_replicates=200,
            )
            self.assertEqual(len(res), 1)
            self.assertAlmostEqual(res[0]["ours_pct"], 100.0)
            self.assertIn("holm_p", res[0])


if __name__ == "__main__":
    unittest.main()
