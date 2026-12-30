"""Orthogonal E/B/S FinFUND pipeline aligned with the paper methodology."""

from __future__ import annotations

import json
from typing import Any

from . import protocol
from .data_tatqa import parse as parse_table
from .executor import execute
from .retrieval import chunks, focus_by_binding, organize, organize_bm25

DEFAULT_MODULES = {"E": True, "B": True, "S": True}


def normalize_modules(modules: dict[str, bool] | None = None) -> dict[str, bool]:
    merged = dict(DEFAULT_MODULES)
    if modules:
        for key, value in modules.items():
            if key not in DEFAULT_MODULES or not isinstance(value, bool):
                raise ValueError(f"invalid module toggle: {key}")
            merged[key] = value
    return merged


class Pipeline:
    def __init__(
        self,
        client: Any,
        codec: Any,
        reranker: Any = None,
        evidence_tokens: int = 2800,
        candidate_count: int = 40,
        modules: dict[str, bool] | None = None,
        focus_tokens: int = 1600,
    ):
        self.client = client
        self.codec = codec
        self.reranker = reranker
        self.budget = evidence_tokens
        self.focus_budget = focus_tokens
        self.candidates = candidate_count
        self.modules = normalize_modules(modules)

    def _source_constrained_fallback(
        self,
        dataset: str,
        question: str,
        full_evidence: dict[str, Any],
        selected_ids: list[str],
    ) -> dict[str, Any]:
        """Fallback on pre-focus evidence E when structured verification or format fails."""
        ctx = full_evidence["readable_text"]
        if dataset == "finqa":
            raw = self.client.complete(
                "fallback",
                protocol.DIRECT_FINQA,
                f"Context:\n{ctx}\n\nQuestion:\n{question}",
            )
            ans = str(protocol.object_with(raw, ["answer"])["answer"]).strip()
            if not ans:
                raise ValueError("empty fallback numeric answer")
            return {
                "status": "abstain" if ans.lower() == "unknown" else "answered",
                "answer": ans,
                "scale": "",
                "source_refs": selected_ids
                or [s["id"] for s in full_evidence["sources"]],
                "fallback_used": True,
                "fallback_raw_answer": raw,
            }
        if dataset == "tatqa":
            raw = self.client.complete(
                "fallback",
                protocol.DIRECT_TATQA,
                f"Context:\n{ctx}\n\nQuestion:\n{question}",
            )
            state, answer, scale = parse_table(raw)
            return {
                "status": {"ok": "answered"}.get(state, state),
                "answer": answer,
                "scale": scale,
                "source_refs": selected_ids
                or [s["id"] for s in full_evidence["sources"]],
                "fallback_used": True,
                "fallback_raw_answer": raw,
            }
        raw = self.client.complete(
            "fallback",
            protocol.ZH_QA,
            f"材料：\n{ctx}\n\n问题：\n{question}",
        )
        ans = protocol.object_with(raw, ["answer"])["answer"]
        if not isinstance(ans, str) or not ans.strip():
            raise ValueError("invalid fallback policy answer")
        return {
            "status": "abstain" if ans.strip() == "依据不足" else "answered",
            "answer": ans.strip(),
            "scale": "",
            "source_refs": selected_ids or [s["id"] for s in full_evidence["sources"]],
            "fallback_used": True,
            "fallback_raw_answer": raw,
        }

    def _direct_solve_without_s(
        self,
        dataset: str,
        question: str,
        solver_evidence: dict[str, Any],
        selected_ids: list[str],
    ) -> dict[str, Any]:
        """Module S=OFF for numeric/tabular tasks: direct answering without dataflow execution."""
        hint = (
            f"Bound source IDs (reference): {json.dumps(selected_ids)}\n\n"
            if selected_ids
            else ""
        )
        prompt_text = f"Context:\n{solver_evidence['readable_text']}\n\n{hint}Question:\n{question}"
        if dataset == "finqa":
            raw = self.client.complete("solve", protocol.DIRECT_FINQA, prompt_text)
            ans = str(protocol.object_with(raw, ["answer"])["answer"]).strip()
            if not ans:
                raise ValueError("empty numeric answer")
            return {
                "raw_answer": raw,
                "status": "abstain" if ans.lower() == "unknown" else "answered",
                "answer": ans,
                "scale": "",
                "source_refs": selected_ids
                or [s["id"] for s in solver_evidence["sources"]],
            }
        raw = self.client.complete("solve", protocol.DIRECT_TATQA, prompt_text)
        state, answer, scale = parse_table(raw)
        return {
            "raw_answer": raw,
            "status": {"ok": "answered"}.get(state, state),
            "answer": answer,
            "scale": scale,
            "source_refs": selected_ids
            or [s["id"] for s in solver_evidence["sources"]],
        }

    def answer(
        self,
        dataset: str,
        item: dict[str, Any],
        prepared_sources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        use_e = self.modules["E"]
        use_b = self.modules["B"]
        use_s = self.modules["S"]
        question = item["question"]
        out: dict[str, Any] = {
            "id": item["id"],
            "dataset": dataset,
            "question": question,
            "modules": dict(self.modules),
            "status": "started",
            "repaired": False,
            "fallback_used": False,
        }
        try:
            # 1. Module E: Needs analysis + budgeted evidence organization (or question-only BM25)
            if use_e:
                raw_needs = self.client.complete(
                    "needs", protocol.NEEDS, {"question": question}
                )
                needs = protocol.needs(raw_needs)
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
                full_evidence = organize(
                    question,
                    needs,
                    sources,
                    self.codec,
                    self.reranker,
                    self.budget,
                    self.candidates,
                )
            else:
                full_evidence = organize_bm25(
                    question, sources, self.codec, self.budget
                )
            out["evidence"] = full_evidence

            abstain_text = (
                "依据不足"
                if dataset in ("university", "multifieldqa_zh")
                else "unknown"
            )
            if not full_evidence["sources"]:
                return dict(out, status="abstain", answer=abstain_text, scale="")

            # 2. Module B: Lightweight source binding + index sanitization + focus compression
            selected_ids: list[str] = []
            bind_issues: list[str] = []
            if use_b:
                bind_prompt = f"Sources:\n{full_evidence['readable_text']}\n\nQuestion:\n{question}"
                raw_bind = self.client.complete("binding", protocol.BIND, bind_prompt)
                selected_ids, bind_issues = protocol.compile_binding(
                    raw_bind, full_evidence
                )
                solver_evidence = focus_by_binding(
                    full_evidence, selected_ids, self.codec, self.focus_budget
                )
            else:
                solver_evidence = full_evidence
            out["bindings"] = selected_ids
            out["bind_issues"] = bind_issues

            # 3. Module S: Structured solving + deterministic execution (or direct answering)
            if dataset in ("finqa", "tatqa"):
                if not use_s:
                    out.update(
                        self._direct_solve_without_s(
                            dataset, question, solver_evidence, selected_ids
                        )
                    )
                    return out

                hint = (
                    f"Bound source IDs (reference): {json.dumps(selected_ids)}\n\n"
                    if selected_ids
                    else ""
                )
                solve_prompt = (
                    f"Evidence:\n{solver_evidence['readable_text']}\n\n"
                    f"{hint}Question:\n{question}"
                )
                sys_prompt = (
                    protocol.FINQA_PROGRAM
                    if dataset == "finqa"
                    else protocol.TATQA_PROGRAM
                )
                raw = self.client.complete("solve", sys_prompt, solve_prompt)
                out["raw_answer"] = raw

                try:
                    out.update(execute(raw, solver_evidence, question, dataset))
                    return out
                except (ValueError, KeyError, TypeError, ArithmeticError) as exc1:
                    out["initial_error"] = str(exc1)
                    out["repaired"] = True
                    repair_prompt = (
                        f"{solve_prompt}\n\nPrevious output:\n{raw[:1200]}\n\n"
                        f"Verification error: {exc1}"
                    )
                    repaired = self.client.complete(
                        "repair_solve", protocol.REPAIR_PROGRAM, repair_prompt
                    )
                    out["repaired_raw_answer"] = repaired
                    try:
                        out.update(
                            execute(repaired, solver_evidence, question, dataset)
                        )
                        return out
                    except (ValueError, KeyError, TypeError, ArithmeticError) as exc2:
                        out["repair_error"] = str(exc2)
                        # Single source-constrained fallback on full pre-focus evidence E
                        try:
                            out.update(
                                self._source_constrained_fallback(
                                    dataset, question, full_evidence, selected_ids
                                )
                            )
                        except (ValueError, KeyError, TypeError) as exc3:
                            out.update(status="invalid_plan", error=str(exc3))
                        return out

            if dataset in ("university", "multifieldqa_zh"):
                zh_prompt = (
                    f"材料：\n{solver_evidence['readable_text']}\n\n问题：\n{question}"
                )
                raw = self.client.complete("solve", protocol.ZH_QA, zh_prompt)
                out["raw_answer"] = raw
                try:
                    ans = protocol.object_with(raw, ["answer"])["answer"]
                    if not isinstance(ans, str) or not ans.strip():
                        raise ValueError("invalid policy answer")
                    out.update(
                        status="abstain" if ans.strip() == "依据不足" else "answered",
                        answer=ans.strip(),
                        scale="",
                        source_refs=selected_ids
                        or [s["id"] for s in solver_evidence["sources"]],
                    )
                except (ValueError, KeyError, TypeError):
                    out.update(
                        self._source_constrained_fallback(
                            dataset, question, full_evidence, selected_ids
                        )
                    )
                return out

            raise ValueError("unsupported dataset")
        except RuntimeError as exc:
            out.update(status="api_error", error=str(exc))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            out.update(status="invalid_format", error=str(exc))
        return out
