"""Shared data loading, HTTP clients, chunking, BM25, and task prompts for baselines."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
METHOD_DIR = ROOT / "method"
if str(METHOD_DIR) not in sys.path:
    sys.path.insert(0, str(METHOD_DIR))

from finfund.data import load as load_dataset  # noqa: E402
from finfund.retrieval import Tokenizer  # noqa: E402

BASELINE_METHODS = (
    "closed",
    "fullcontext",
    "bm25",
    "dense",
    "dos",
    "pot",
    "fincards",
    "finlongdocagent",
    "lightrag",
)

PROMPTS = {
    "finqa": (
        "Answer the financial question using only the supplied context. "
        'Return JSON with one key "answer" containing the numeric result, '
        '"yes", "no", or "unknown" if the context is insufficient.'
    ),
    "tatqa": (
        "Answer the hybrid table-text financial question using only the supplied context. "
        'Return JSON with keys "answer" (string or list of strings) and "scale" '
        '("", "thousand", "million", "billion", or "percent"). '
        'Use answer="unknown", scale="" if insufficient.'
    ),
    "university": (
        "依据所给高校财务制度和办事指南回答问题，使用中文，保留适用条件、金额和必要步骤。"
        '只返回JSON对象，唯一键"answer"，其值为回答字符串。材料不足时明确回答“依据不足”。不要编造规定。'
    ),
    "multifieldqa_zh": (
        "依据所给材料回答问题，使用中文，准确、简洁、直接给出最终答案，不要冗长解释。"
        '只返回JSON对象，唯一键"answer"，其值为回答字符串。材料不足时明确回答“依据不足”。不要编造内容。'
    ),
}


def load_items(dataset, data_path=None, corpus_path=None):
    return load_dataset(dataset, data_path, corpus_path)


def terms(text):
    return re.findall(r"[\u3400-\u9fff]|[a-z]+|\d+(?:\.\d+)?", str(text).lower())


def bm25_scores(query, texts, k1=1.5, b=0.75):
    counts = [Counter(terms(t)) for t in texts]
    df = Counter(tok for c in counts for tok in c)
    n = len(counts)
    avg = sum(sum(c.values()) for c in counts) / max(1, n)
    if not avg:
        return [0.0] * n
    q_terms = terms(query)
    scores = []
    for c in counts:
        dl = sum(c.values())
        val = 0.0
        for tok in q_terms:
            tf = c[tok]
            if not tf:
                continue
            idf = math.log(1.0 + (n - df[tok] + 0.5) / (df[tok] + 0.5))
            val += idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg))
        scores.append(val)
    return scores


def cosine_scores(query_vec, doc_vecs):
    def _dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def _norm(v):
        return math.sqrt(sum(x * x for x in v))

    qn = _norm(query_vec)
    if qn == 0:
        return [0.0] * len(doc_vecs)
    out = []
    for vec in doc_vecs:
        dn = _norm(vec)
        out.append(_dot(query_vec, vec) / (qn * dn) if dn > 0 else 0.0)
    return out


def chunk_sources(sources, codec, chunk_tokens=512, overlap_tokens=0):
    if overlap_tokens < 0 or overlap_tokens >= chunk_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap < chunk_tokens")
    chunks = []
    for src in sources:
        text = str(src.get("text") or "")
        if not text.strip():
            continue
        offsets = codec.offsets(text)
        if not offsets:
            continue
        step = max(1, chunk_tokens - overlap_tokens)
        pos = 0
        while pos < len(offsets):
            end_idx = min(len(offsets), pos + chunk_tokens)
            start_char = offsets[pos][0]
            end_char = offsets[end_idx - 1][1]
            piece = text[start_char:end_char]
            if piece.strip():
                chunks.append(
                    {
                        "id": f"C{len(chunks):04d}",
                        "source_id": src.get("id", ""),
                        "title": src.get("title", ""),
                        "text": piece,
                        "start": start_char,
                        "end": end_char,
                    }
                )
            if end_idx >= len(offsets):
                break
            pos += step
    return chunks


def pack_ranked(ranked_chunks, codec, budget_tokens):
    selected = []
    text = ""
    for chunk, score in ranked_chunks:
        header = f"[source={chunk['id']}]"
        piece = (chunk.get("title") + "\n" if chunk.get("title") else "") + chunk[
            "text"
        ]
        candidate = f"{text}\n\n{header}\n{piece}" if text else f"{header}\n{piece}"
        if codec.count(candidate) <= budget_tokens:
            text = candidate
            selected.append(
                {
                    "id": chunk["id"],
                    "source_id": chunk.get("source_id", ""),
                    "score": float(score),
                }
            )
    return text, selected


def middle_truncate(text, codec, max_tokens):
    if codec.count(text) <= max_tokens:
        return text
    offsets = codec.offsets(text)
    if len(offsets) <= max_tokens:
        return text
    half = max(1, max_tokens // 2)
    head_end = offsets[half - 1][1]
    tail_start = offsets[len(offsets) - half][0]
    return text[:head_end] + "\n...\n" + text[tail_start:]


def extract_json_object(raw):
    text = str(raw or "").strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group())
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def parse_baseline_output(dataset, raw):
    obj = extract_json_object(raw)
    if obj is None:
        return {"status": "invalid_format", "answer": None, "scale": ""}
    if dataset == "tatqa":
        ans = obj.get("answer")
        scale = str(obj.get("scale", "") or "")
        if ans is None or (isinstance(ans, str) and not ans.strip()):
            return {"status": "abstain", "answer": "unknown", "scale": ""}
        if not isinstance(ans, (str, list)):
            return {"status": "invalid_format", "answer": None, "scale": ""}
        if isinstance(ans, str) and ans.strip().lower() in ("unknown", "依据不足"):
            return {"status": "abstain", "answer": ans.strip(), "scale": ""}
        return {"status": "answered", "answer": ans, "scale": scale}
    ans = obj.get("answer")
    if ans is None:
        return {"status": "invalid_format", "answer": None, "scale": ""}
    ans_str = str(ans).strip()
    if not ans_str:
        return {"status": "invalid_format", "answer": None, "scale": ""}
    if ans_str.lower() in ("unknown", "依据不足"):
        return {"status": "abstain", "answer": ans_str, "scale": ""}
    return {"status": "answered", "answer": ans_str, "scale": ""}


def system_prompt(dataset, closed=False):
    prompt = PROMPTS[dataset]
    if closed:
        prompt = prompt.replace(
            "using only the supplied context", "from your own knowledge"
        )
        prompt = prompt.replace("依据所给高校财务制度和办事指南", "依据已有知识")
        prompt = prompt.replace("依据所给材料", "依据已有知识")
    return prompt


class ChatClient:
    """OpenAI-compatible JSON chat client with per-request receipt logging."""

    def __init__(self, config, directory, codec=None):
        self.config = config
        self.directory = Path(directory)
        self.codec = codec
        self.calls = []
        self.key = os.environ.get(config.get("api_key_env", ""), "")
        if config.get("api_key_env") and not self.key:
            raise ValueError(
                "missing API key environment variable: " + config["api_key_env"]
            )
        self.directory.mkdir(parents=True, exist_ok=True)

    def complete(self, stage, system, user, max_tokens=None, json_mode=True):
        messages = (
            [{"role": "system", "content": system}, {"role": "user", "content": user}]
            if system
            else [{"role": "user", "content": user}]
        )
        if self.codec and self.codec.count(
            json.dumps(messages, ensure_ascii=False)
        ) > self.config.get("max_input_tokens", 16000):
            raise ValueError("request exceeds max_input_tokens at " + stage)
        body = {
            "model": self.config["model"],
            "messages": messages,
            "temperature": self.config.get("temperature", 0),
            "max_tokens": max_tokens or self.config.get("max_output_tokens", 2048),
            "stream": False,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.config.get("seed") is not None:
            body["seed"] = self.config["seed"]
        extra = self.config.get("extra_body", {})
        if not isinstance(extra, dict) or set(extra) & set(body):
            raise ValueError("extra_body cannot replace core request fields")
        body.update(extra)
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = Request(
            self.config["base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
        )
        receipt = {"stage": stage, "request": body, "status": "started", "usage": None}
        start = time.monotonic()
        try:
            with urlopen(
                request, timeout=self.config.get("timeout_seconds", 120)
            ) as response:
                obj = json.loads(response.read().decode("utf-8"))
            receipt["response"] = obj
            receipt["usage"] = obj.get("usage")
            choice = obj["choices"][0]
            finish_reason = choice.get("finish_reason")
            receipt["finish_reason"] = finish_reason
            content = choice["message"].get("content")
            if finish_reason == "length":
                receipt["status"] = "truncated"
                return content if isinstance(content, str) else ""
            if finish_reason not in (None, "stop"):
                raise ValueError("response did not finish normally")
            if not isinstance(content, str):
                raise ValueError("missing text response")
            receipt["status"] = "completed"
            return content
        except HTTPError as exc:
            receipt.update(status="api_error", error=f"HTTP {exc.code}")
            raise RuntimeError(f"HTTP {exc.code} at {stage}") from None
        except (URLError, TimeoutError, OSError):
            receipt.update(status="api_error", error="connection or timeout error")
            raise RuntimeError("API connection failed at " + stage) from None
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            receipt.update(status="invalid_response", error=str(exc))
            raise RuntimeError("Invalid API response at " + stage) from None
        finally:
            receipt["seconds"] = time.monotonic() - start
            self.calls.append(receipt)
            path = self.directory / f"{len(self.calls):02d}-{stage}.json"
            path.write_text(
                json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
            )


class EmbedClient:
    """OpenAI-compatible /embeddings client with in-memory deduplication."""

    def __init__(self, config):
        self.config = config
        self.key = os.environ.get(config.get("api_key_env", ""), "")
        self.cache = {}

    def embed(self, texts, batch_size=32):
        missing = [t for t in texts if t not in self.cache]
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            body = {"model": self.config["model"], "input": batch}
            headers = {"Content-Type": "application/json"}
            if self.key:
                headers["Authorization"] = "Bearer " + self.key
            req = Request(
                self.config["base_url"].rstrip("/") + "/embeddings",
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                headers=headers,
            )
            try:
                with urlopen(
                    req, timeout=self.config.get("timeout_seconds", 120)
                ) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                items = sorted(obj["data"], key=lambda r: r["index"])
                if len(items) != len(batch):
                    raise ValueError("embedding count mismatch")
                for txt, item in zip(batch, items):
                    self.cache[txt] = [float(x) for x in item["embedding"]]
            except HTTPError as exc:
                raise RuntimeError(f"Embedding HTTP {exc.code}") from None
            except (URLError, TimeoutError, OSError):
                raise RuntimeError("Embedding connection failed") from None
        return [self.cache[t] for t in texts]


def make_tokenizer(name):
    return Tokenizer(name)
