"""LightRAG baseline."""

from __future__ import annotations

from collections import defaultdict

from .common import (
    chunk_sources,
    cosine_scores,
    extract_json_object,
    pack_ranked,
    parse_baseline_output,
    system_prompt,
)

EXTRACT_PROMPT = (
    "Extract salient entities and relations from the chunk. Return JSON with keys: "
    '"entities" (list of {"name": str, "type": str, "description": str}) and '
    '"relations" (list of {"source": str, "target": str, "description": str}).'
)
KEYWORDS_PROMPT = (
    "Extract high-level thematic keywords and low-level specific entity keywords "
    'from the question. Return JSON with keys "high_level" and "low_level" (string lists).'
)


def _build_graph(chunks, client, prepared_graph=None):
    if prepared_graph is not None:
        return prepared_graph
    entities = {}
    relations = []
    entity_chunks = defaultdict(set)
    for chunk in chunks:
        raw = client.complete(
            f"extract_{chunk['id']}",
            EXTRACT_PROMPT,
            f"Chunk {chunk['id']}:\n{chunk['text']}",
            max_tokens=512,
        )
        obj = extract_json_object(raw) or {}
        for ent in obj.get("entities") or []:
            if not isinstance(ent, dict) or not ent.get("name"):
                continue
            name = str(ent["name"]).strip()
            desc = str(ent.get("description") or "").strip()
            if name not in entities:
                entities[name] = {
                    "name": name,
                    "type": str(ent.get("type") or "CONCEPT"),
                    "description": desc,
                }
            elif desc and desc not in entities[name]["description"]:
                entities[name]["description"] += "; " + desc
            entity_chunks[name].add(chunk["id"])
        for rel in obj.get("relations") or []:
            if not isinstance(rel, dict) or not (
                rel.get("source") and rel.get("target")
            ):
                continue
            relations.append(
                {
                    "source": str(rel["source"]).strip(),
                    "target": str(rel["target"]).strip(),
                    "description": str(rel.get("description") or "").strip(),
                    "chunk_id": chunk["id"],
                }
            )
    return {
        "entities": list(entities.values()),
        "relations": relations,
        "entity_chunks": {k: sorted(v) for k, v in entity_chunks.items()},
    }


def _pack_lines(items, fmt, codec, budget):
    lines = []
    for entry in items:
        line = fmt(entry)
        trial = "\n".join(lines + [line])
        if codec.count(trial) <= budget:
            lines.append(line)
    return "\n".join(lines)


def run_lightrag(
    dataset,
    item,
    client,
    codec,
    runtime,
    embedder,
    prepared_chunks=None,
    prepared_vectors=None,
    prepared_graph=None,
):
    if embedder is None:
        raise ValueError("lightrag baseline requires an embedding client")
    chunks = (
        prepared_chunks
        if prepared_chunks is not None
        else chunk_sources(
            item["sources"],
            codec,
            chunk_tokens=runtime.get("lightrag_chunk_tokens", 256),
            overlap_tokens=0,
        )
    )
    graph = _build_graph(chunks, client, prepared_graph=prepared_graph)

    kw_raw = client.complete(
        "keywords",
        KEYWORDS_PROMPT,
        f"Question:\n{item['question']}",
        max_tokens=256,
    )
    kw_obj = extract_json_object(kw_raw) or {}
    low_kw = " ".join(str(x) for x in (kw_obj.get("low_level") or []))
    high_kw = " ".join(str(x) for x in (kw_obj.get("high_level") or []))

    doc_vecs = (
        prepared_vectors
        if prepared_vectors is not None
        else embedder.embed([c["text"] for c in chunks])
    )
    q_vec = embedder.embed([item["question"]])[0]
    chunk_scores = cosine_scores(q_vec, doc_vecs)

    # Score entities and relations via embedding similarity against extracted keywords.
    graph_top_k = runtime.get("graph_top_k", 60)
    entities = graph["entities"]
    selected_entities = []
    if entities:
        ent_texts = [f"{e['name']} ({e['type']}): {e['description']}" for e in entities]
        ent_vecs = embedder.embed(ent_texts)
        ent_q = embedder.embed([low_kw or item["question"]])[0]
        ent_scores = cosine_scores(ent_q, ent_vecs)
        ent_order = sorted(range(len(entities)), key=lambda i: (-ent_scores[i], i))[
            :graph_top_k
        ]
        selected_entities = [entities[i] for i in ent_order]

    relations = graph["relations"]
    selected_relations = []
    if relations:
        rel_texts = [
            f"{r['source']} -> {r['target']}: {r['description']}" for r in relations
        ]
        rel_vecs = embedder.embed(rel_texts)
        rel_q = embedder.embed([high_kw or item["question"]])[0]
        rel_scores = cosine_scores(rel_q, rel_vecs)
        rel_order = sorted(range(len(relations)), key=lambda i: (-rel_scores[i], i))[
            :graph_top_k
        ]
        selected_relations = [relations[i] for i in rel_order]

    # Boost chunks linked to top entities.
    linked_ids = {
        cid
        for ent in selected_entities[:10]
        for cid in graph["entity_chunks"].get(ent["name"], [])
    }
    chunk_top_k = runtime.get("chunk_top_k", 20)
    boosted = [
        (
            chunks[i],
            chunk_scores[i] + (0.1 if chunks[i]["id"] in linked_ids else 0.0),
        )
        for i in range(len(chunks))
    ]
    boosted.sort(key=lambda pair: (-pair[1], pair[0]["id"]))
    chunk_text, selected_chunks = pack_ranked(
        boosted[:chunk_top_k], codec, runtime.get("source_tokens", 2048)
    )

    entity_block = _pack_lines(
        selected_entities,
        lambda e: f"- {e['name']} ({e['type']}): {e['description']}",
        codec,
        runtime.get("entity_tokens", 384),
    )
    relation_block = _pack_lines(
        selected_relations,
        lambda r: f"- {r['source']} -> {r['target']}: {r['description']}",
        codec,
        runtime.get("relation_tokens", 384),
    )

    context = (
        f"-----Entities-----\n{entity_block}\n\n"
        f"-----Relationships-----\n{relation_block}\n\n"
        f"-----Sources-----\n{chunk_text}"
    )
    raw = client.complete(
        "answer",
        system_prompt(dataset, closed=False),
        f"Context:\n{context}\n\nQuestion:\n{item['question']}",
    )
    parsed = parse_baseline_output(dataset, raw)
    return {
        "id": item["id"],
        "dataset": dataset,
        "method": "lightrag",
        "question": item["question"],
        "selected": selected_chunks,
        "graph_stats": {
            "entities": len(selected_entities),
            "relations": len(selected_relations),
        },
        "raw_answer": raw,
        **parsed,
    }
