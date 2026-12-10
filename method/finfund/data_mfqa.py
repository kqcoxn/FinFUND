"""MultiFieldQA-zh dataset adapter; gold answers are excluded from inference inputs."""

import json
from pathlib import Path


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


def load_items(data_path):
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
    return items
