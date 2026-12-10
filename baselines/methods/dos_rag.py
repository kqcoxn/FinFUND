"""DOS-RAG baseline."""

from __future__ import annotations

from .common import (
    chunk_sources,
    cosine_scores,
    parse_baseline_output,
    system_prompt,
)


def run_dos(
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
        raise ValueError("dos baseline requires an embedding client")
    chunk_cap = runtime.get("dos_chunk_tokens", 100)
    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else chunk_sources(item["sources"], codec, chunk_tokens=chunk_cap)
    )
    doc_vecs = (
        prepared_vectors
        if prepared_vectors is not None
        else embedder.embed([c["text"] for c in chunks])
    )
    q_vec = embedder.embed([item["question"]])[0]
    scores = cosine_scores(q_vec, doc_vecs)
    budget = runtime.get("evidence_tokens", 2048)

    # Select ranked prefix within evidence budget, then restore document order.
    order = sorted(range(len(chunks)), key=lambda idx: (-scores[idx], idx))
    chosen = []
    running_text = ""
    for idx in order:
        piece = chunks[idx]["text"]
        trial = f"{running_text}\n{piece}" if running_text else piece
        if codec.count(trial) <= budget:
            running_text = trial
            chosen.append((idx, float(scores[idx])))

    chosen.sort(key=lambda pair: pair[0])
    evidence = "\n".join(chunks[idx]["text"] for idx, _ in chosen)
    selected = [{"id": chunks[idx]["id"], "score": score} for idx, score in chosen]
    raw = client.complete(
        "answer",
        system_prompt(dataset, closed=False),
        f"Context:\n{evidence}\n\nQuestion:\n{item['question']}",
    )
    parsed = parse_baseline_output(dataset, raw)
    return {
        "id": item["id"],
        "dataset": dataset,
        "method": "dos",
        "question": item["question"],
        "selected": selected,
        "raw_answer": raw,
        **parsed,
    }
