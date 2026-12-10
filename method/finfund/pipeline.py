"""Unified evidence organization, fact binding, and contract-checked solving."""

from . import policy, protocol
from .data_tatqa import parse as parse_table
from .executor import execute
from .retrieval import chunks, organize, organize_bm25

DEFAULT_MODULES = {"E": True, "B": True, "S": True}
CONDITION_MARKERS = (
    "但",
    "除非",
    "除外",
    "否则",
    "原则上",
    "不得",
    "不予",
    "以下",
    "以上",
)


def normalize_modules(modules=None):
    merged = dict(DEFAULT_MODULES)
    if modules:
        for key, value in modules.items():
            if key not in DEFAULT_MODULES or not isinstance(value, bool):
                raise ValueError(f"invalid module toggle: {key}")
            merged[key] = value
    return merged


def _condition_missing(answer, selected_units, needs):
    text = str(answer or "")
    if not text or text.strip() == "依据不足":
        return False
    source_text = "\n".join(u["text"] for u in selected_units)
    for marker in CONDITION_MARKERS:
        if marker in source_text and marker not in text:
            return True
    for cond in needs.get("conditions", []):
        tokens = [tok for tok in cond.strip().split() if len(tok) >= 2]
        if tokens and not any(tok in text for tok in tokens):
            return True
    return False


class Pipeline:
    def __init__(
        self,
        client,
        codec,
        reranker=None,
        evidence_tokens=3000,
        candidate_count=40,
        modules=None,
    ):
        self.client = client
        self.codec = codec
        self.reranker = reranker
        self.budget = evidence_tokens
        self.candidates = candidate_count
        self.modules = normalize_modules(modules)

    def answer(self, dataset, item, prepared_sources=None):
        use_e = self.modules["E"]
        use_b = self.modules["B"]
        use_s = self.modules["S"]
        out = {
            "id": item["id"],
            "dataset": dataset,
            "question": item["question"],
            "modules": dict(self.modules),
            "status": "started",
        }
        try:
            if use_e:
                raw = self.client.complete(
                    "needs", protocol.NEEDS, {"question": item["question"]}
                )
                needs = protocol.needs(raw)
            else:
                needs = {"slots": [], "conditions": []}
            out["needs"] = needs

            sources = (
                prepared_sources
                if prepared_sources is not None
                else chunks(item["sources"], self.codec)
            )
            if use_e:
                if self.reranker is None:
                    raise ValueError("reranker is required when module E is enabled")
                evidence = organize(
                    item["question"],
                    needs,
                    sources,
                    self.codec,
                    self.reranker,
                    self.budget,
                    self.candidates,
                )
            else:
                evidence = organize_bm25(
                    item["question"], sources, self.codec, self.budget
                )
            out["evidence"] = evidence

            abstain_text = (
                "依据不足"
                if dataset in ("university", "multifieldqa_zh")
                else "unknown"
            )
            if not evidence["sources"]:
                return dict(out, status="abstain", answer=abstain_text)

            roles = {
                f"R{i}": slot
                for i, slot in enumerate(
                    needs["slots"]
                    or ["Facts and conditions needed to answer the question"]
                )
            }
            if use_b:
                payload = {"question": item["question"], "roles": roles, **evidence}
                raw = self.client.complete("binding", protocol.BIND, payload)
                bound = protocol.bindings(raw, roles, evidence)
            else:
                bound = []
            out["bindings"] = bound

            payload = {
                "question": item["question"],
                "needs": needs,
                **evidence,
                "bindings": bound,
            }
            if dataset == "finqa":
                if not use_b:
                    raw = self.client.complete(
                        "solve",
                        protocol.DIRECT_NUMERIC,
                        {
                            "question": item["question"],
                            "sources": evidence["sources"],
                        },
                    )
                    out["raw_answer"] = raw
                    ans = str(protocol.object_with(raw, ["answer"])["answer"]).strip()
                    if not ans:
                        raise ValueError("empty numeric answer")
                    out.update(
                        status="abstain" if ans.lower() == "unknown" else "answered",
                        answer=ans,
                        source_refs=[s["id"] for s in evidence["sources"]],
                    )
                else:
                    raw = self.client.complete("solve", protocol.NUMERIC, payload)
                    out["raw_answer"] = raw
                    try:
                        out.update(execute(raw, evidence, item["question"]))
                    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
                        if not use_s:
                            out.update(status="invalid_plan", error=str(exc))
                        else:
                            repair_payload = {
                                **payload,
                                "previous_raw": raw,
                                "validation_error": str(exc),
                            }
                            repaired = self.client.complete(
                                "repair_solve", protocol.REPAIR_NUMERIC, repair_payload
                            )
                            out["repaired_raw_answer"] = repaired
                            try:
                                out.update(
                                    execute(repaired, evidence, item["question"])
                                )
                            except (
                                ValueError,
                                KeyError,
                                TypeError,
                                ArithmeticError,
                            ) as exc2:
                                out.update(status="invalid_plan", error=str(exc2))
            elif dataset == "tatqa":
                solve_payload = (
                    payload
                    if use_b
                    else {
                        "question": item["question"],
                        "sources": evidence["sources"],
                    }
                )
                raw = self.client.complete("solve", protocol.TABLE, solve_payload)
                out["raw_answer"] = raw
                state, answer, scale = parse_table(raw)
                out.update(
                    status={"ok": "answered"}.get(state, state),
                    answer=answer,
                    scale=scale,
                )
            elif dataset in ("university", "multifieldqa_zh"):
                if use_s:
                    available = policy.units(
                        evidence, item["question"], self.codec, self.budget
                    )
                    raw = self.client.complete(
                        "select",
                        protocol.SELECT,
                        {
                            "question": item["question"],
                            "units": available,
                            "roles": roles,
                            "numbers": evidence["numbers"] if use_b else {},
                            "bindings": bound,
                        },
                    )
                    try:
                        selected = policy.select(raw, available)
                        out["selection_status"] = "selected" if selected else "empty"
                    except (ValueError, KeyError, TypeError):
                        selected = []
                        out["selection_status"] = "invalid"
                    selected = selected or available
                else:
                    selected = [
                        {
                            "id": s["id"],
                            "ref": s["id"],
                            "title": s.get("title", ""),
                            "text": s["text"],
                            "dependencies": [],
                        }
                        for s in evidence["sources"]
                    ]
                    out["selection_status"] = "direct"

                out["selected_units"] = selected
                if not selected:
                    return dict(out, status="abstain", answer="依据不足")

                prompt = protocol.REWRITE if dataset == "university" else protocol.QA_ZH
                raw = self.client.complete(
                    "rewrite",
                    prompt,
                    {"question": item["question"], "evidence": selected},
                )
                out["raw_answer"] = raw
                answer = protocol.object_with(raw, ["answer"])["answer"]
                if not isinstance(answer, str) or not answer.strip():
                    raise ValueError("invalid policy answer")

                if use_s and _condition_missing(answer, selected, needs):
                    repair_raw = self.client.complete(
                        "repair_condition",
                        protocol.REPAIR_CONDITION,
                        {
                            "question": item["question"],
                            "evidence": selected,
                            "previous_answer": answer,
                            "conditions": needs.get("conditions", []),
                        },
                    )
                    out["repaired_raw_answer"] = repair_raw
                    try:
                        candidate = protocol.object_with(repair_raw, ["answer"])[
                            "answer"
                        ]
                        if isinstance(candidate, str) and candidate.strip():
                            answer = candidate
                    except (ValueError, KeyError, TypeError):
                        pass

                out.update(
                    status="abstain" if answer.strip() == "依据不足" else "answered",
                    answer=answer,
                    source_refs=sorted({u["ref"] for u in selected}),
                )
            else:
                raise ValueError("unsupported dataset")
        except RuntimeError as exc:
            out.update(status="api_error", error=str(exc))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            out.update(status="invalid_format", error=str(exc))
        return out
