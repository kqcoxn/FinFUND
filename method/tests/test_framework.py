import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

METHOD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(METHOD))
from finfund import protocol
from finfund.client import Client
from finfund.data import load
from finfund.data_mfqa import DEFAULT_SPLIT_IDS
from finfund.data_mfqa import load_items as load_mfqa
from finfund.executor import execute
from finfund.pipeline import Pipeline
from finfund.retrieval import chunks, focus_by_binding, organize, organize_bm25


class Codec:
    def count(self, text):
        return len(text)

    def offsets(self, text):
        return [(i, i + 1) for i in range(len(text))]


class Ranker:
    def score(self, query, texts):
        return [float(len(texts) - i) for i in range(len(texts))]


def fixture(dataset, directory):
    """Create synthetic adapter inputs; no benchmark records are bundled."""
    if dataset == "finqa":
        rows = [
            {
                "id": "synthetic-finqa",
                "pre_text": ["Revenue is 100."],
                "table": [["year", "revenue"], ["2025", "100"]],
                "post_text": [],
                "qa": {
                    "question": "What is revenue?",
                    "exe_ans": "GOLD_SECRET",
                    "gold_inds": {"text_0": "GOLD_SECRET"},
                    "program": "GOLD_SECRET",
                },
            }
        ]
    else:
        rows = [
            {
                "table": {
                    "uid": "synthetic-table",
                    "table": [["year", "revenue"], ["2025", "100"]],
                },
                "paragraphs": [{"order": 1, "text": "Revenue is 100."}],
                "questions": [
                    {
                        "uid": "synthetic-tatqa",
                        "question": "What is revenue?",
                        "answer": "GOLD_SECRET",
                        "answer_type": "span",
                        "scale": "",
                        "derivation": "GOLD_SECRET",
                    }
                ],
            }
        ]
    path = Path(directory) / (dataset + ".json")
    path.write_text(json.dumps(rows), encoding="utf-8")
    return path


def response(value, finish_reason="stop"):
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return io.BytesIO(
        json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": content},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        ).encode()
    )


class FrameworkTests(unittest.TestCase):
    def test_external_datasets_and_gold_isolation(self):
        rows = load("university")
        self.assertEqual(len(rows), 349)
        for r in rows:
            self.assertEqual(set(r), {"id", "question", "sources"})
        self.assertEqual(len(load("university")[0]["sources"]), 86)
        with tempfile.TemporaryDirectory() as d:
            for ds in ("finqa", "tatqa"):
                with self.assertRaisesRegex(ValueError, "requires data_path"):
                    load(ds)
                rows = load(ds, fixture(ds, d))
                self.assertEqual(len(rows), 1)
                self.assertEqual(set(rows[0]), {"id", "question", "sources"})
                self.assertNotIn("GOLD_SECRET", json.dumps(rows))

    def test_mfqa_180_split_alignment(self):
        ids = [
            line.strip()
            for line in DEFAULT_SPLIT_IDS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(len(ids), 180)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "mfqa_200.jsonl"
            rows = [
                {"_id": qid, "input": f"Q {i}", "context": f"Ctx {i}"}
                for i, qid in enumerate(ids + ["extra-1", "extra-2"])
            ]
            p.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            loaded = load_mfqa(p)
            self.assertEqual(len(loaded), 180)
            self.assertEqual([x["id"] for x in loaded], ids)

    def test_source_slices_budget_and_focus_closure(self):
        sources = [
            {
                "id": "D0",
                "title": "规定",
                "text": "可以报销。\n但须审批。",
                "location": {"document": 0},
            },
            {
                "id": "D1",
                "title": "其他",
                "text": "无关说明内容。" * 40,
                "location": {"document": 1},
            },
        ]
        split = chunks(sources, Codec())
        self.assertIn("S1", split[0]["deps"])
        packed = organize(
            "报销", {"slots": [], "conditions": []}, split, Codec(), Ranker(), 2000, 40
        )
        focused = focus_by_binding(packed, ["S0"], Codec(), focus_budget=80)
        ids = [s["id"] for s in focused["sources"]]
        self.assertIn("S0", ids)
        self.assertIn("S1", ids)

    def test_dataflow_executor_checks_and_examples(self):
        evidence = {
            "sources": [
                {
                    "id": "S0",
                    "kind": "table_header",
                    "text": "Metric | 2024 | 2023 (in millions)",
                },
                {
                    "id": "S1",
                    "kind": "table_row",
                    "text": "Revenue; 2024: $1,200; 2023: $1,000; Margin: 12.5%",
                },
                {
                    "id": "S5",
                    "kind": "table_row",
                    "text": "Total debt: 817,388",
                },
                {
                    "id": "S6",
                    "kind": "table_row",
                    "text": "Total assets: 3,644,331",
                },
                {
                    "id": "S7",
                    "kind": "table_row",
                    "text": "Restructuring costs: 17,845 and 17,202",
                },
                {
                    "id": "S12",
                    "kind": "table_row",
                    "text": "Index: 224.65 vs 100",
                },
                {
                    "id": "S13",
                    "kind": "table_row",
                    "text": "Shares issued: 1,939,734 and 1,937,141",
                },
            ],
            "numbers": {
                "N0": {"raw": "1,200", "source": "S1"},
                "N1": {"raw": "1,000", "source": "S1"},
                "N2": {"raw": "12.5%", "source": "S1"},
                "N3": {"raw": "817,388", "source": "S5"},
                "N4": {"raw": "3,644,331", "source": "S6"},
                "N5": {"raw": "17,845", "source": "S7"},
                "N6": {"raw": "17,202", "source": "S7"},
                "N7": {"raw": "224.65", "source": "S12"},
                "N8": {"raw": "100", "source": "S12"},
                "N9": {"raw": "1,939,734", "source": "S13"},
                "N10": {"raw": "1,937,141", "source": "S13"},
            },
        }
        # Exact logged examples from docs/examples.md execute cleanly
        ex1 = execute(
            '{ "program": "answer = 817388 / 3644331" }', evidence, "ratio?", "finqa"
        )
        self.assertEqual(ex1["status"], "executed")
        self.assertAlmostEqual(float(ex1["answer"]), 817388 / 3644331, places=7)
        self.assertEqual(set(ex1["source_refs"]), {"S5", "S6"})

        ex2 = execute(
            '{ "program": "answer = pct(224.65 / 100 - 1)" }',
            evidence,
            "return?",
            "finqa",
        )
        self.assertEqual(ex2["answer"], "1.2465")

        ex3 = execute(
            '{ "program": "answer = 1939734 + 1937141" }', evidence, "total?", "finqa"
        )
        self.assertEqual(ex3["answer"], "3876875")

        # TAT-QA relative_change scales to percentage value with scale="percent"
        tat1 = execute(
            json.dumps(
                {
                    "program": "a = src('S1','1,200')\nb = src('S1','1,000')\nanswer = relative_change(a, b)",
                    "scale": "percent",
                }
            ),
            evidence,
            "change?",
            "tatqa",
        )
        self.assertEqual(tat1["answer"], "20")
        self.assertEqual(tat1["scale"], "percent")

        # Dimensional protection: currency difference tagged as percent is corrected
        tat2 = execute(
            json.dumps(
                {
                    "program": "a = src('S1','$1,200')\nb = src('S1','$1,000')\nanswer = a - b",
                    "scale": "percent",
                }
            ),
            evidence,
            "diff?",
            "tatqa",
        )
        self.assertEqual(tat2["answer"], "200")
        self.assertEqual(tat2["scale"], "million")

        # Security, source-membership, step-limit, unit-conflict, and div-zero guards
        for bad in [
            json.dumps({"program": "import os\nanswer = 1"}),
            json.dumps({"program": "answer = 9999 - 1000"}),
            json.dumps({"program": "answer = src('S1','$1,200') / src('S1','12.5%')"}),
            json.dumps({"program": "answer = 1200 / C0"}),
            json.dumps(
                {"program": "a=1200+1000\nb=a+1000\nc=b+1000\nd=c+1000\nanswer=d+1000"}
            ),
        ]:
            with self.assertRaises(ValueError):
                execute(bad, evidence, "check?", "finqa")

    def test_orthogonal_ebs_modules_and_fallback(self):
        item = {
            "id": "sample",
            "question": "What is Revenue change?",
            "sources": [
                {
                    "id": "T0",
                    "title": "",
                    "text": "Metric | 2024 | 2023",
                    "location": {"cells": ["Metric", "2024", "2023"]},
                },
                {
                    "id": "T1",
                    "title": "",
                    "text": "Revenue | 120 | 100",
                    "location": {"cells": ["Revenue", "120", "100"]},
                },
            ],
        }
        cfg = {
            "model": "mock",
            "base_url": "http://localhost:1234/v1",
            "api_key_env": "",
            "seed": 42,
            "max_input_tokens": 20000,
        }

        # B=False, S=True: skips binding, STILL runs dataflow executor
        with tempfile.TemporaryDirectory() as d:
            replies = [
                {"slots": ["Revenue"], "conditions": []},
                {"program": "answer = relative_change(120, 100)"},
            ]
            with patch(
                "finfund.client.urlopen", side_effect=[response(r) for r in replies]
            ) as http:
                client = Client(cfg, d, Codec())
                res = Pipeline(
                    client,
                    Codec(),
                    Ranker(),
                    10000,
                    modules={"E": True, "B": False, "S": True},
                ).answer("finqa", item)
            self.assertEqual(res["status"], "executed")
            self.assertEqual(res["answer"], "0.2")
            self.assertEqual(http.call_count, 2)

        # B=True, S=False: runs binding, skips dataflow executor -> direct answer
        with tempfile.TemporaryDirectory() as d:
            replies = [
                {"slots": ["Revenue"], "conditions": []},
                {"sources": ["S1"]},
                {"answer": "0.2"},
            ]
            with patch(
                "finfund.client.urlopen", side_effect=[response(r) for r in replies]
            ) as http:
                client = Client(cfg, d, Codec())
                res = Pipeline(
                    client,
                    Codec(),
                    Ranker(),
                    10000,
                    modules={"E": True, "B": True, "S": False},
                ).answer("finqa", item)
            self.assertEqual(res["status"], "answered")
            self.assertEqual(res["answer"], "0.2")
            self.assertEqual(res["bindings"], ["S1"])
            self.assertEqual(http.call_count, 3)

        # Repair fails -> source-constrained fallback on full evidence E
        with tempfile.TemporaryDirectory() as d:
            replies = [
                {"slots": ["Revenue"], "conditions": []},
                {"sources": ["S1"]},
                {"program": "answer = 9999 - 100"},  # fails source membership
                {"program": "answer = 8888 - 100"},  # repair still fails
                {"answer": "0.2"},  # fallback succeeds
            ]
            with patch(
                "finfund.client.urlopen", side_effect=[response(r) for r in replies]
            ) as http:
                client = Client(cfg, d, Codec())
                res = Pipeline(client, Codec(), Ranker(), 10000).answer("finqa", item)
            self.assertTrue(res["repaired"])
            self.assertTrue(res["fallback_used"])
            self.assertEqual(res["status"], "answered")
            self.assertEqual(res["answer"], "0.2")
            self.assertEqual(http.call_count, 5)

        # E=False uses pure BM25 without deps
        ev_no_e = organize_bm25(
            "Revenue", chunks(item["sources"], Codec()), Codec(), 10000
        )
        self.assertEqual([s["id"] for s in ev_no_e["sources"]], ["S1"])
        self.assertEqual(ev_no_e["sources"][0]["deps"], [])

    def test_all_pipelines_and_truncated_response(self):
        item = {
            "id": "sample",
            "question": "What is revenue?",
            "sources": [
                {
                    "id": "D0",
                    "title": "report",
                    "text": "Revenue is 100.",
                    "location": {},
                }
            ],
        }
        cfg = {
            "model": "mock",
            "base_url": "http://localhost:1234/v1",
            "api_key_env": "",
            "seed": 42,
            "max_input_tokens": 20000,
        }
        for ds, answers, expected, status in [
            ("finqa", [{"program": "answer = 100"}], "100", "executed"),
            (
                "tatqa",
                [{"program": "answer = 100", "scale": "million"}],
                "100",
                "executed",
            ),
            (
                "university",
                [{"answer": "依据所给材料，收入为100。"}],
                "依据所给材料，收入为100。",
                "answered",
            ),
        ]:
            replies = [
                {"slots": ["revenue"], "conditions": []},
                {"sources": ["S0"]},
            ] + answers
            with tempfile.TemporaryDirectory() as d:
                with patch(
                    "finfund.client.urlopen", side_effect=[response(r) for r in replies]
                ):
                    client = Client(cfg, d, Codec())
                    result = Pipeline(client, Codec(), Ranker(), 10000).answer(ds, item)
                self.assertEqual(result["answer"], expected)
                self.assertEqual(result["status"], status)

        # finish_reason="length" records status="truncated" instead of aborting as api_error
        with tempfile.TemporaryDirectory() as d:
            with patch(
                "finfund.client.urlopen",
                return_value=response('{"program":', finish_reason="length"),
            ):
                client = Client(cfg, d)
                content = client.complete("solve", "instruction", "prompt")
            self.assertEqual(content, '{"program":')
            receipt = json.loads(next(Path(d).glob("*.json")).read_text())
            self.assertEqual(receipt["status"], "truncated")
            self.assertEqual(receipt["finish_reason"], "length")

    def test_cli_config_and_secret_redaction(self):
        spec = importlib.util.spec_from_file_location("finfund_run", METHOD / "run.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        base = json.loads((METHOD / "config.example.json").read_text())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "config.json"
            path.write_text(json.dumps(base))
            parsed = cli.read_config(path)
            self.assertEqual(parsed["api"]["seed"], 42)
            self.assertEqual(parsed["runtime"]["focus_tokens"], 1600)
            self.assertEqual(parsed["output_dir"], str((Path(d) / "outputs").resolve()))

        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, {"TEST_KEY": "private-test-value"}),
        ):
            with patch(
                "finfund.client.urlopen",
                return_value=response({"slots": [], "conditions": []}),
            ):
                client = Client(
                    {
                        "model": "mock",
                        "base_url": "http://localhost/v1",
                        "api_key_env": "TEST_KEY",
                    },
                    d,
                )
                client.complete("needs", protocol.NEEDS, {"question": "test"})
            text = next(Path(d).glob("*.json")).read_text()
            self.assertNotIn("private-test-value", text)
            self.assertNotIn("Authorization", text)


if __name__ == "__main__":
    unittest.main()
