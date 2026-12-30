"""MultiFieldQA-zh dataset adapter; gold answers are excluded from inference inputs."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_IDS = ROOT / "docs" / "multifieldqa_zh_test_180_ids.txt"


def _read_rows(data_path):
    text = Path(data_path).read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        rows = json.loads(stripped)
        if not isinstance(rows, list):
            raise ValueError("MultiFieldQA-zh JSON file must contain a list")
        return rows
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_items(data_path, split_ids_path=None):
    rows = _read_rows(data_path)
    items = []
    for index, row in enumerate(rows):
        qid = str(row.get("_id") or row.get("id") or f"mfqa-{index:04d}")
        question = str(row.get("input") or row.get("question") or "").strip()
        context = str(row.get("context") or "")
        if not question:
            raise ValueError(f"missing question at MultiFieldQA-zh item {qid}")
        sources = [
            {
                "id": "D0",
                "title": str(row.get("title") or ""),
                "text": context,
                "location": {"document": 0},
            }
        ]
        items.append({"id": qid, "question": question, "sources": sources})

    # When given the full official 200-question file, align with the documented 180-question split.
    ids_file = Path(split_ids_path) if split_ids_path else DEFAULT_SPLIT_IDS
    if ids_file.is_file():
        allowed_ids = [
            line.strip()
            for line in ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        by_id = {item["id"]: item for item in items}
        if allowed_ids and all(qid in by_id for qid in allowed_ids):
            return [by_id[qid] for qid in allowed_ids]
    return items
