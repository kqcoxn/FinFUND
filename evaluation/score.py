"""Offline scoring CLI for FinFUND and baseline output directories."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
ROOT = EVAL_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import (  # noqa: E402
    score_finqa,
    score_multifieldqa_zh,
    score_tatqa,
    score_university,
)

METRICS_BY_DATASET = {
    "finqa": ("em", "tolerant"),
    "tatqa": ("em", "f1", "scale"),
    "university": ("em", "char_f1"),
    "multifieldqa_zh": ("qa_f1_zh", "em", "char_f1"),
}
OK_STATUSES = {"executed", "answered", "completed"}


def load_golds(dataset, data_path=None):
    if dataset == "university":
        rows = json.loads(
            Path(data_path or ROOT / "university-dataset/qa.json").read_text(
                encoding="utf-8"
            )
        )
        return {f"university-{i:04d}": r["answer"] for i, r in enumerate(rows)}
    if not data_path:
        raise ValueError(f"{dataset} requires --data-path")
    path = Path(data_path)
    text = path.read_text(encoding="utf-8").strip()
    if dataset == "multifieldqa_zh":
        rows = (
            json.loads(text)
            if text.startswith("[")
            else [json.loads(line) for line in text.splitlines() if line.strip()]
        )
        return {
            str(r.get("_id") or r.get("id") or f"mfqa-{i:04d}"): r.get("answers", [])
            for i, r in enumerate(rows)
        }
    rows = json.loads(text)
    if dataset == "finqa":
        return {r["id"]: r["qa"]["exe_ans"] for r in rows}
    if dataset == "tatqa":
        return {q["uid"]: q for item in rows for q in item["questions"]}
    raise ValueError("unsupported dataset: " + dataset)


def load_predictions(run_dir):
    run_path = Path(run_dir)
    if run_path.is_file():
        text = run_path.read_text(encoding="utf-8").strip()
        return (
            json.loads(text)
            if text.startswith("[")
            else [json.loads(line) for line in text.splitlines() if line.strip()]
        )
    rows = []
    for ans_file in sorted(run_path.glob("*/answer.json")):
        rows.append(json.loads(ans_file.read_text(encoding="utf-8")))
    return rows


def evaluate_predictions(dataset, predictions, golds):
    scored = []
    statuses = Counter()
    for row in predictions:
        qid = row["id"]
        if qid not in golds:
            raise ValueError(f"missing gold entry for id: {qid}")
        status = row.get("status", "answered")
        statuses[status] += 1
        ok = status in OK_STATUSES
        if dataset == "finqa":
            scores = score_finqa(row.get("answer"), golds[qid], ok=ok)
        elif dataset == "tatqa":
            scores = score_tatqa(
                row.get("answer"), row.get("scale", ""), golds[qid], ok=ok
            )
        elif dataset == "university":
            scores = score_university(row.get("answer"), golds[qid], ok=ok)
        else:
            scores = score_multifieldqa_zh(row.get("answer"), golds[qid], ok=ok)
        scored.append({"id": qid, "status": status, "scores": scores})

    n = len(scored)
    metrics_pct = {
        k: (100.0 * sum(r["scores"][k] for r in scored) / n if n else 0.0)
        for k in METRICS_BY_DATASET[dataset]
    }
    primary_pct = 100.0 * sum(r["scores"]["primary"] for r in scored) / n if n else 0.0
    return {
        "dataset": dataset,
        "n": n,
        "primary_pct": primary_pct,
        "metrics_pct": metrics_pct,
        "statuses": dict(statuses),
        "rows": scored,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=tuple(METRICS_BY_DATASET))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    golds = load_golds(args.dataset, args.data_path)
    preds = load_predictions(args.run_dir)
    report = evaluate_predictions(args.dataset, preds, golds)

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "scored.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (args.out_dir / "metrics.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            fields = ["dataset", "n", "primary_pct", *METRICS_BY_DATASET[args.dataset]]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerow(
                {
                    "dataset": report["dataset"],
                    "n": report["n"],
                    "primary_pct": f"{report['primary_pct']:.4f}",
                    **{k: f"{v:.4f}" for k, v in report["metrics_pct"].items()},
                }
            )
    summary_only = {k: v for k, v in report.items() if k != "rows"}
    print(json.dumps(summary_only, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
