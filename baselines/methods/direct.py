"""Basic comparison baselines: closed-book, full-context, BM25, and dense retrieval."""

from __future__ import annotations

from .common import (
    bm25_scores,
    chunk_sources,
    cosine_scores,
    middle_truncate,
    pack_ranked,
    parse_baseline_output,
    system_prompt,
)


def run_closed(dataset, item, client, codec, runtime):
    del codec, runtime
    raw = client.complete(
        "answer",
        system_prompt(dataset, closed=True),
        f"Question:\n{item['question']}",
    )
    parsed = parse_baseline_output(dataset, raw)
    return {
        "id": item["id"],
        "dataset": dataset,
        "method": "closed",
        "question": item["question"],
        "raw_answer": raw,
        **parsed,
    }


def run_fullcontext(dataset, item, client, codec, runtime):
    full_text = "\n\n".join(
        ((s.get("title") + "\n") if s.get("title") else "") + str(s.get("text") or "")
        for s in item["sources"]
    )
    budget = runtime.get("fullcontext_tokens", 6000)
    context = middle_truncate(full_text, codec, budget)
    raw = client.complete(
        "answer",
        system_prompt(dataset, closed=False),
        f"Context:\n{context}\n\nQuestion:\n{item['question']}",
    )
    parsed = parse_baseline_output(dataset, raw)
    return {
        "id": item["id"],
        "dataset": dataset,
        "method": "fullcontext",
        "question": item["question"],
        "context_tokens": codec.count(context),
        "raw_answer": raw,
        **parsed,
    }


def run_bm25(dataset, item, client, codec, runtime, prepared_chunks=None):
    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else chunk_sources(
            item["sources"],
            codec,
            chunk_tokens=runtime.get("chunk_tokens", 512),
            overlap_tokens=runtime.get("overlap_tokens", 0),
        )
    )
    scores = bm25_scores(item["question"], [c["text"] for c in chunks])
    ranked = [
        (chunks[i], scores[i])
        for i in sorted(range(len(chunks)), key=lambda idx: (-scores[idx], idx))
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
        "method": "bm25",
        "question": item["question"],
        "selected": selected,
        "raw_answer": raw,
        **parsed,
    }


def run_dense(
    dataset,
    item,
    client,
    codec,
    runtime,
    embedder,
    prepared_chunks=None,
    prepared_vectors=None,
):
    if embedder is None:
        raise ValueError("dense baseline requires an embedding client")
    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else chunk_sources(
            item["sources"],
            codec,
            chunk_tokens=runtime.get("chunk_tokens", 512),
            overlap_tokens=runtime.get("overlap_tokens", 0),
        )
    )
    doc_vecs = (
        prepared_vectors
        if prepared_vectors is not None
        else embedder.embed([c["text"] for c in chunks])
    )
    q_vec = embedder.embed([item["question"]])[0]
    scores = cosine_scores(q_vec, doc_vecs)
    ranked = [
        (chunks[i], scores[i])
        for i in sorted(range(len(chunks)), key=lambda idx: (-scores[idx], idx))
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
        "method": "dense",
        "question": item["question"],
        "selected": selected,
        "raw_answer": raw,
        **parsed,
    }
