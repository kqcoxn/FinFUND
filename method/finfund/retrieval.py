"""Evidence organization (E), question-only BM25 baseline, and binding focus (B)."""

from __future__ import annotations

import math
import re
from collections import Counter
from copy import deepcopy
from typing import Any

from .data_numeric_tools import NUMBER, parse_literal

QUALIFYING_MARKERS = (
    "但",
    "除非",
    "除外",
    "否则",
    "原则上",
    "不得",
    "不予",
    "以下",
    "以上",
    "不超过",
    "不低于",
    "特殊情况",
)


def terms(text: str) -> list[str]:
    return re.findall(r"[\u3400-\u9fff]|[a-z]+|\d+(?:\.\d+)?", text.lower())


def bm25(query: str, sources: list[dict[str, Any]]) -> list[float]:
    counts = [Counter(terms(s.get("title", "") + " " + s["text"])) for s in sources]
    df = Counter(t for c in counts for t in c)
    avg = sum(sum(c.values()) for c in counts) / max(1, len(counts))
    if avg <= 0:
        return [0.0] * len(sources)
    q_terms = set(terms(query))
    return [
        sum(
            math.log(1 + (len(counts) - df[t] + 0.5) / (df[t] + 0.5))
            * c[t]
            * 2.2
            / (c[t] + 1.2 * (0.25 + 0.75 * sum(c.values()) / avg))
            for t in q_terms
            if c[t]
        )
        for c in counts
    ]


def render_source_block(source: dict[str, Any]) -> str:
    title = source.get("title", "")
    header = f"[{source['id']}] {title}\n" if title else f"[{source['id']}]\n"
    return header + source["text"]


def chunks(
    sources: list[dict[str, Any]], codec: Any, cap: int = 220
) -> list[dict[str, Any]]:
    """Split source materials into indexed units with 1-hop structural/qualifying deps."""
    result: list[dict[str, Any]] = []
    last_header_id: str | None = None
    for source in sources:
        text = source["text"]
        loc = source.get("location", {})
        is_table = bool(loc.get("cells"))
        if is_table:
            ranges = [(0, len(text))]
        else:
            ranges = []
            for m in re.finditer(r"[^\r\n]+", text):
                start = m.start()
                while start < m.end():
                    offsets = codec.offsets(text[start : m.end()])
                    end = m.end() if len(offsets) <= cap else start + offsets[cap][0]
                    if end <= start:
                        raise ValueError(
                            "tokenizer cannot produce character-safe chunks"
                        )
                    ranges.append((start, end))
                    start = end
        doc_unit_ids: list[str] = []
        for idx_r, (start, end) in enumerate(ranges):
            seg = text[start:end]
            if not seg.strip():
                continue
            sid = f"S{len(result)}"
            kind = "table_row" if is_table else "text"
            if is_table and last_header_id is None:
                kind = "table_header"
                last_header_id = sid
            deps: list[str] = []
            if kind == "table_row" and last_header_id is not None:
                deps.append(last_header_id)
            result.append(
                {
                    **source,
                    "id": sid,
                    "origin": source["id"],
                    "kind": kind,
                    "order": len(result),
                    "start": start,
                    "end": end,
                    "text": seg,
                    "deps": deps,
                }
            )
            doc_unit_ids.append(sid)
            # Link adjacent qualifying clauses within the same document
            if idx_r > 0 and any(mk in seg for mk in QUALIFYING_MARKERS):
                prev_id = doc_unit_ids[-2]
                prev_u = result[int(prev_id[1:])]
                if sid not in prev_u["deps"]:
                    prev_u["deps"].append(sid)
    return result


def _extract_numbers(selected: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    numbers: dict[str, dict[str, Any]] = {}
    for source in selected:
        for match in NUMBER.finditer(source["text"]):
            try:
                parse_literal(match[0])
            except ValueError:
                continue
            numbers[f"N{len(numbers)}"] = {
                "raw": match[0],
                "source": source["id"],
                "start": source.get("start", 0) + match.start(),
                "end": source.get("start", 0) + match.end(),
            }
    return numbers


def _finalize_evidence(
    selected: list[dict[str, Any]],
    rank_order: list[str],
    codec: Any,
    enable_e: bool,
) -> dict[str, Any]:
    kept_ids = {s["id"] for s in selected}
    normalized = [
        {
            **s,
            "deps": [d for d in s.get("deps", []) if d in kept_ids] if enable_e else [],
        }
        for s in selected
    ]
    readable = "\n\n".join(render_source_block(s) for s in normalized)
    return {
        "sources": normalized,
        "numbers": _extract_numbers(normalized),
        "readable_text": readable,
        "tokens": codec.count(readable),
        "rank_order": [sid for sid in rank_order if sid in kept_ids],
        "enable_e": enable_e,
    }


def organize_bm25(
    question: str,
    sources: list[dict[str, Any]],
    codec: Any,
    budget: int,
) -> dict[str, Any]:
    """Module E=OFF: pure question-only BM25 (score > 0), no deps or order restore."""
    values = bm25(question, sources)
    ranked = [
        sources[i]
        for i in sorted(range(len(sources)), key=lambda idx: (-values[idx], idx))
        if values[i] > 0
    ]
    if not ranked and sources:
        ranked = [sources[0]]
    selected: list[dict[str, Any]] = []
    used = 0
    for unit in ranked:
        cost = codec.count(render_source_block(unit)) + 2
        if selected and used + cost > budget:
            break
        selected.append(unit)
        used += cost
    return _finalize_evidence(
        selected, [s["id"] for s in selected], codec, enable_e=False
    )


def organize(
    question: str,
    needs: dict[str, list[str]],
    sources: list[dict[str, Any]],
    codec: Any,
    reranker: Any,
    budget: int,
    candidate_count: int,
) -> dict[str, Any]:
    """Module E=ON: multi-query RRF + semantic reranking + 1-hop dependency closure."""
    queries = [question] + needs.get("slots", []) + needs.get("conditions", [])
    rrf = [0.0] * len(sources)
    for query in queries:
        if not query.strip():
            continue
        values = bm25(query, sources)
        for rank, i in enumerate(
            sorted(range(len(sources)), key=lambda i: (-values[i], i))
        ):
            rrf[i] += 1.0 / (61.0 + rank)
    cand_indices = sorted(range(len(sources)), key=lambda i: (-rrf[i], i))[
        :candidate_count
    ]
    candidates = [sources[i] for i in cand_indices]
    semantic = reranker.score(
        question, [s.get("title", "") + "\n" + s["text"] for s in candidates]
    )
    if len(semantic) != len(candidates) or not all(math.isfinite(x) for x in semantic):
        raise ValueError("invalid reranker scores")
    rerank_order = sorted(range(len(candidates)), key=lambda i: (-semantic[i], i))
    rerank_rank = {idx: pos for pos, idx in enumerate(rerank_order)}
    fused_order = sorted(
        range(len(candidates)),
        key=lambda i: (
            -(0.4 / (61.0 + i) + 0.6 / (61.0 + rerank_rank[i])),
            candidates[i]["order"],
        ),
    )
    ranked = [candidates[i] for i in fused_order]
    by_id = {s["id"]: s for s in sources}

    kept: dict[str, dict[str, Any]] = {}
    used = 0

    def try_pack(unit: dict[str, Any], force: bool = False) -> None:
        nonlocal used
        closure = [unit["id"]] + [d for d in unit.get("deps", []) if d in by_id]
        add_ids = [cid for cid in closure if cid not in kept]
        if not add_ids:
            return
        cost = sum(codec.count(render_source_block(by_id[cid])) + 2 for cid in add_ids)
        if not force and kept and used + cost > budget:
            return
        for cid in add_ids:
            kept[cid] = by_id[cid]
        used += cost

    for unit in ranked:
        try_pack(unit, force=not kept)

    # Expand remaining table rows and nearby units within remaining token budget
    if len(kept) < len(sources) and used < budget:
        leftover_tables = [
            s
            for s in sources
            if s["id"] not in kept and s.get("kind") in ("table_header", "table_row")
        ]
        leftover_others = [
            s
            for s in sources
            if s["id"] not in kept
            and s.get("kind") not in ("table_header", "table_row")
        ]
        for unit in leftover_tables + leftover_others:
            try_pack(unit, force=False)

    ordered = sorted(kept.values(), key=lambda s: s["order"])
    rank_ids = [u["id"] for u in ranked if u["id"] in kept]
    for s in ordered:
        if s["id"] not in rank_ids:
            rank_ids.append(s["id"])
    return _finalize_evidence(ordered, rank_ids, codec, enable_e=True)


def focus_by_binding(
    evidence: dict[str, Any],
    selected_ids: list[str],
    codec: Any,
    focus_budget: int = 1600,
) -> dict[str, Any]:
    """Length-driven focus compression anchored on bound IDs and their 1-hop deps."""
    if evidence["tokens"] <= focus_budget or not selected_ids:
        return evidence

    by_id = {s["id"]: s for s in evidence["sources"]}
    kept: dict[str, dict[str, Any]] = {}
    used = 0

    def try_add(seed_id: str, force: bool = False) -> None:
        nonlocal used
        if seed_id not in by_id:
            return
        deps = by_id[seed_id].get("deps", []) if evidence.get("enable_e", True) else []
        closure = [seed_id] + [d for d in deps if d in by_id]
        add_ids = [cid for cid in closure if cid not in kept]
        if not add_ids:
            return
        cost = sum(codec.count(render_source_block(by_id[cid])) + 2 for cid in add_ids)
        if not force and kept and used + cost > focus_budget:
            return
        for cid in add_ids:
            kept[cid] = deepcopy(by_id[cid])
        used += cost

    for sid in selected_ids:
        try_add(sid, force=not kept)
    for sid in evidence.get("rank_order", [s["id"] for s in evidence["sources"]]):
        if used >= focus_budget:
            break
        try_add(sid, force=False)
    if not kept:
        return evidence

    ordered = sorted(kept.values(), key=lambda s: s.get("order", 0))
    return _finalize_evidence(
        ordered,
        evidence.get("rank_order", []),
        codec,
        enable_e=bool(evidence.get("enable_e", True)),
    )


class Tokenizer:
    def __init__(self, name: str):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            name, use_fast=True, trust_remote_code=False
        )
        if not self.tokenizer.is_fast:
            raise ValueError("a fast tokenizer with offsets is required")

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True
        )["offset_mapping"]

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))


class Reranker:
    def __init__(self, name: str, device: str = "auto"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = (
            ("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )
        self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=False)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(
                name, trust_remote_code=False
            )
            .to(self.device)
            .eval()
        )
        self.limit = min(
            8192,
            int(self.tokenizer.model_max_length),
            int(getattr(self.model.config, "max_position_embeddings", 8194)) - 2,
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        result: list[float] = []
        for start in range(0, len(texts), 4):
            pairs = [[query, text] for text in texts[start : start + 4]]
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.limit,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.inference_mode():
                result.extend(
                    self.model(**inputs).logits.view(-1).float().cpu().tolist()
                )
        return result
