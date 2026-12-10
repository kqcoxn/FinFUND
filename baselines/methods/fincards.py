"""FinCARDS baseline."""

from __future__ import annotations

import json

from .common import (
    bm25_scores,
    chunk_sources,
    extract_json_object,
    pack_ranked,
    parse_baseline_output,
    system_prompt,
)

CARD_PROMPT = (
    "Extract a structured metadata card for the supplied evidence chunk. "
    "Return JSON with keys: claim_role, evidence_type, temporal_anchor, "
    "scope_signature, measurement_basis, strength_score (0..1), summary."
)
INTENT_PROMPT = (
    "Identify the query's target metric/answer type, temporal focus, and scope "
    'requirements. Return JSON with keys: "target_role", "temporal_focus", "scope".'
)
LISTWISE_PROMPT = (
    "Rank the candidate evidence chunks by direct usefulness for answering the question. "
    'Return JSON with one key "ranked_ids", an array of chunk IDs from best to worst.'
)


def _build_cards(chunks, client, prepared_cards=None):
    if prepared_cards is not None:
        return prepared_cards
    cards = []
    for chunk in chunks:
        raw = client.complete(
            f"card_{chunk['id']}",
            CARD_PROMPT,
            f"Chunk {chunk['id']}:\n{chunk['text']}",
            max_tokens=384,
        )
        obj = extract_json_object(raw) or {"summary": chunk["text"][:200]}
        cards.append({"id": chunk["id"], "card": obj})
    return cards


def _card_bonus(intent, card):
    bonus = 0.0
    if not isinstance(card, dict):
        return bonus
    try:
        bonus += 0.2 * max(0.0, min(1.0, float(card.get("strength_score", 0.5))))
    except (TypeError, ValueError):
        pass
    intent_text = json.dumps(intent, ensure_ascii=False).lower()
    card_text = json.dumps(card, ensure_ascii=False).lower()
    for field in ("temporal_focus", "scope", "target_role"):
        val = str(intent.get(field) or "").strip().lower()
        if val and val in card_text:
            bonus += 0.15
    if (
        intent_text
        and card.get("claim_role")
        and str(card["claim_role"]).lower() in intent_text
    ):
        bonus += 0.1
    return bonus


def run_fincards(
    dataset,
    item,
    client,
    codec,
    runtime,
    prepared_chunks=None,
    prepared_cards=None,
):
    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else chunk_sources(
            item["sources"],
            codec,
            chunk_tokens=runtime.get("chunk_tokens", 512),
            overlap_tokens=0,
        )
    )
    cards = _build_cards(chunks, client, prepared_cards=prepared_cards)
    card_map = {c["id"]: c["card"] for c in cards}

    intent_raw = client.complete(
        "query_intent",
        INTENT_PROMPT,
        f"Question:\n{item['question']}",
        max_tokens=256,
    )
    intent = extract_json_object(intent_raw) or {}

    lexical = bm25_scores(item["question"], [c["text"] for c in chunks])
    stage1_top = sorted(range(len(chunks)), key=lambda idx: (-lexical[idx], idx))[
        : runtime.get("fincards_candidates", 25)
    ]

    scored_stage2 = []
    for idx in stage1_top:
        cid = chunks[idx]["id"]
        score = lexical[idx] + _card_bonus(intent, card_map.get(cid, {}))
        scored_stage2.append((idx, score))
    scored_stage2.sort(key=lambda pair: (-pair[1], pair[0]))

    rerank_pool = [chunks[idx] for idx, _ in scored_stage2[:12]]
    if len(rerank_pool) > 1:
        compact = [
            {"id": c["id"], "card": card_map.get(c["id"], {}), "text": c["text"][:300]}
            for c in rerank_pool
        ]
        list_raw = client.complete(
            "listwise_rerank",
            LISTWISE_PROMPT,
            json.dumps(
                {"question": item["question"], "candidates": compact},
                ensure_ascii=False,
            ),
            max_tokens=256,
        )
        list_obj = extract_json_object(list_raw) or {}
        ranked_ids = [
            str(cid)
            for cid in (list_obj.get("ranked_ids") or [])
            if isinstance(cid, str)
        ]
    else:
        ranked_ids = [c["id"] for c in rerank_pool]

    rank_pos = {cid: pos for pos, cid in enumerate(ranked_ids)}
    pool_map = {c["id"]: c for c in rerank_pool}
    ordered_chunks = sorted(
        rerank_pool,
        key=lambda c: (rank_pos.get(c["id"], len(rerank_pool)), c["id"]),
    )
    for idx, _ in scored_stage2[12:]:
        if chunks[idx]["id"] not in pool_map:
            ordered_chunks.append(chunks[idx])

    ranked = [
        (chunk, float(len(ordered_chunks) - pos))
        for pos, chunk in enumerate(ordered_chunks)
    ]
    evidence, selected = pack_ranked(
        ranked, codec, runtime.get("evidence_tokens", 2048)
    )
    raw = client.complete(
        "answer",
        system_prompt(dataset, closed=False),
        f"Context:\n{evidence}\n\nQuestion:\n{item['question']}",
    )
    parsed = parse_baseline_output(dataset, raw)
    return {
        "id": item["id"],
        "dataset": dataset,
        "method": "fincards",
        "question": item["question"],
        "selected": selected,
        "raw_answer": raw,
        **parsed,
    }
