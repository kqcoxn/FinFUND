"""FinLongDocAgent baseline."""

from __future__ import annotations

from .common import (
    chunk_sources,
    cosine_scores,
    extract_json_object,
    pack_ranked,
    parse_baseline_output,
)

EXPANSION_PROMPT = (
    "Expand the financial/policy question into key target concepts, accounts, or "
    "calculation formula needed for retrieval. Return JSON with one key "
    '"expanded_query" (a concise retrieval query string).'
)
SOLVER_PROMPTS = {
    "finqa": (
        "Answer using the supplied report evidence and expanded query. "
        'Return JSON with keys "reasoning" (string) and "answer" (numeric string, '
        '"yes", "no", or "unknown").'
    ),
    "tatqa": (
        "Answer using the supplied report evidence and expanded query. "
        'Return JSON with keys "reasoning", "answer" (string or list of strings), '
        'and "scale" ("", "thousand", "million", "billion", or "percent").'
    ),
    "university": (
        "依据所给制度材料和检索扩展信息回答问题，保留适用条件和数值边界。"
        '只返回JSON，包含"reasoning"与"answer"两个字符串键。不足则answer填“依据不足”。'
    ),
    "multifieldqa_zh": (
        "依据所给材料和检索扩展信息回答问题，使用中文，准确简洁给出答案。"
        '只返回JSON，包含"reasoning"与"answer"两个字符串键。不足则answer填“依据不足”。'
    ),
}
EVAL_PROMPT = (
    "Check whether the proposed answer and reasoning cover all components of the "
    'question without missing evidence. Return JSON with key "complete" (boolean) '
    'and "feedback" (empty string or "NONE" if complete, otherwise missing items).'
)


def run_finlongdocagent(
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
        raise ValueError("finlongdocagent baseline requires an embedding client")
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
    doc_vecs = (
        prepared_vectors
        if prepared_vectors is not None
        else embedder.embed([c["text"] for c in chunks])
    )
    max_rounds = runtime.get("max_rounds", 3)
    top_k = runtime.get("retrieval_top_k", 8)
    budget = runtime.get("evidence_tokens", 2048)

    feedback = ""
    last_raw = ""
    last_selected = []
    trace = []

    for rnd in range(1, max_rounds + 1):
        exp_input = item["question"] + (
            f"\n\nMissing components from last round: {feedback}" if feedback else ""
        )
        exp_raw = client.complete(
            f"round{rnd}_expansion", EXPANSION_PROMPT, exp_input, max_tokens=256
        )
        exp_obj = extract_json_object(exp_raw) or {}
        query = str(exp_obj.get("expanded_query") or item["question"]).strip()

        q_vec = embedder.embed([f"query: {query}"])[0]
        scores = cosine_scores(q_vec, doc_vecs)
        order = sorted(range(len(chunks)), key=lambda idx: (-scores[idx], idx))[:top_k]
        ranked = [(chunks[idx], scores[idx]) for idx in order]
        evidence, selected = pack_ranked(ranked, codec, budget)
        last_selected = selected

        solver_user = (
            f"# Question\n{item['question']}\n\n"
            f"# Expanded Query\n{query}\n\n"
            f"# Evidence\n{evidence}"
        )
        last_raw = client.complete(
            f"round{rnd}_solving", SOLVER_PROMPTS[dataset], solver_user
        )

        eval_raw = client.complete(
            f"round{rnd}_evaluation",
            EVAL_PROMPT,
            f"Question:\n{item['question']}\n\nProposed Answer:\n{last_raw}",
            max_tokens=256,
        )
        eval_obj = extract_json_object(eval_raw) or {}
        fb = str(eval_obj.get("feedback") or "").strip()
        done = bool(eval_obj.get("complete")) or fb.upper() in ("NONE", "NONE.")
        trace.append({"round": rnd, "query": query, "done": done, "feedback": fb})
        if done:
            break
        feedback = fb

    parsed = parse_baseline_output(dataset, last_raw)
    return {
        "id": item["id"],
        "dataset": dataset,
        "method": "finlongdocagent",
        "question": item["question"],
        "rounds": len(trace),
        "trace": trace,
        "selected": last_selected,
        "raw_answer": last_raw,
        **parsed,
    }
