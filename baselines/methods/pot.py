"""Program of Thoughts (PoT) baseline with isolated Python execution."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys

from .common import bm25_scores, chunk_sources, middle_truncate, pack_ranked

POT_PROMPTS = {
    "finqa": (
        "You are a financial numerical reasoning assistant using Program of Thoughts (PoT).\n"
        "Use only the supplied context to answer the question by writing a concise, "
        "self-contained Python program.\n"
        "Requirements:\n"
        "1. Wrap your final executable Python code in a single ```python ... ``` code block.\n"
        "2. Use descriptive variable names grounded in the financial context and perform "
        "all arithmetic in Python.\n"
        "3. Assign the final result to a variable named `answer`:\n"
        "   - For numeric answers, assign a Python int or float.\n"
        "   - For a proportion or percentage change, assign the decimal ratio "
        "(e.g., (new - old) / old, NOT multiplied by 100).\n"
        "   - For a difference explicitly requested in percentage points, assign the "
        "percentage-point value.\n"
        '   - For yes/no questions, assign `"yes"` or `"no"`.\n'
        '   - If the context is insufficient, assign `"unknown"`.\n'
        "4. Do not import external modules (only `math` and `Decimal` are pre-imported "
        "if needed). Do not read files or use network."
    ),
    "tatqa": (
        "You are a financial QA assistant using Program of Thoughts (PoT) for tabular "
        "and textual reports.\n"
        "Use only the supplied context to answer the question by writing a concise, "
        "self-contained Python program.\n"
        "Requirements:\n"
        "1. Wrap your final executable Python code in a single ```python ... ``` code block.\n"
        "2. Assign two variables in Python: `answer` and `scale`.\n"
        '   - `scale` MUST be one of: "", "thousand", "million", "billion", "percent".\n'
        "   - For arithmetic or counting questions, define descriptive variables from the "
        "context, compute the result in Python, and assign the numeric result to `answer` "
        "and the appropriate unit scale to `scale` (for percent, multiply ratio by 100 and "
        'set scale="percent"; do not multiply amounts by their scale).\n'
        "   - For single-span extraction questions, assign the exact extracted text string "
        'to `answer` and `scale = ""`.\n'
        "   - For multi-span extraction questions, assign a Python list of exact extracted "
        'strings to `answer` and `scale = ""`.\n'
        '   - If the context is insufficient, assign `answer = "unknown"` and `scale = ""`.\n'
        "3. Do not import external modules (only `math` and `Decimal` are pre-imported "
        "if needed)."
    ),
    "university": (
        "你是一个使用程序化思维（Program of Thoughts, PoT）的问答助手。\n"
        "请仅依据所给材料，编写一段简短、自包含的 Python 代码来给出问题的中文答案。\n"
        "要求：\n"
        "1. 将最终可执行的 Python 代码放在单个 ```python ... ``` 代码块中。\n"
        "2. 如涉及数值比较、期限或条件核对，可用 Python 变量清晰表示后再生成结论；"
        "最后将简洁准确的中文答案字符串赋值给变量 `answer`。\n"
        '3. 若材料不足以回答问题，请设置 `answer = "依据不足"`。\n'
        "4. 不要导入外部库，不要读写文件或访问网络。"
    ),
    "multifieldqa_zh": (
        "你是一个使用程序化思维（Program of Thoughts, PoT）的问答助手。\n"
        "请仅依据所给材料，编写一段简短、自包含的 Python 代码来给出问题的中文答案。\n"
        "要求：\n"
        "1. 将最终可执行的 Python 代码放在单个 ```python ... ``` 代码块中。\n"
        "2. 如涉及数值比较、期限或条件核对，可用 Python 变量清晰表示后再生成结论；"
        "最后将简洁准确的中文答案字符串赋值给变量 `answer`。\n"
        '3. 若材料不足以回答问题，请设置 `answer = "依据不足"`。\n'
        "4. 不要导入外部库，不要读写文件或访问网络。"
    ),
}

TATQA_SCALES = {"", "thousand", "million", "billion", "percent"}

_SANDBOX_DRIVER = r"""
import json, math, sys
from decimal import Decimal

code = sys.stdin.read()

def _noop_print(*args, **kwargs):
    pass

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter, "float": float,
    "int": int, "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "print": _noop_print, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip, "True": True, "False": False, "None": None,
}
env = {"__builtins__": SAFE_BUILTINS, "math": math, "Decimal": Decimal}
try:
    exec(compile(code, "<pot>", "exec"), env, env)
except Exception as exc:
    print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
    sys.exit(0)

if "answer" not in env:
    print(json.dumps({"ok": False, "error": "missing_answer_var"}))
    sys.exit(0)

def norm(v):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [norm(x) for x in v]
    return str(v)

out = {"ok": True, "answer": norm(env["answer"])}
if "scale" in env:
    out["scale"] = norm(env["scale"])
print(json.dumps(out, ensure_ascii=False))
"""


def extract_python_code(raw):
    text = str(raw or "")
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    if re.search(r"(?m)^\s*answer\s*=", text):
        return text.strip()
    return None


def execute_pot_sandbox(code, timeout_s=5.0):
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _SANDBOX_DRIVER],
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout"}
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": f"returncode_{proc.returncode}: {proc.stderr.strip()[:200]}",
        }
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return {"ok": False, "error": "empty_stdout"}
    try:
        return json.loads(lines[-1])
    except ValueError as exc:
        return {"ok": False, "error": f"bad_sandbox_json: {exc}"}


def _normalize_pot_result(dataset, sandbox):
    if not sandbox.get("ok"):
        return {
            "status": "invalid_plan",
            "answer": None,
            "scale": "",
            "error": str(sandbox.get("error") or "execution_failed"),
        }
    val = sandbox.get("answer")
    if dataset == "finqa":
        if isinstance(val, bool):
            ans = "yes" if val else "no"
        elif isinstance(val, (int, float)):
            if not math.isfinite(val):
                return {"status": "invalid_plan", "answer": None, "scale": ""}
            ans = repr(float(val)) if isinstance(val, float) else str(val)
        elif isinstance(val, str):
            ans = val.strip()
        else:
            return {"status": "invalid_plan", "answer": None, "scale": ""}
        if not ans:
            return {"status": "invalid_plan", "answer": None, "scale": ""}
        if ans.lower() == "unknown":
            return {"status": "abstain", "answer": "unknown", "scale": ""}
        return {"status": "answered", "answer": ans, "scale": ""}

    if dataset == "tatqa":
        scale = str(sandbox.get("scale", "") or "").strip().lower()
        if scale not in TATQA_SCALES:
            scale = ""
        if isinstance(val, list):
            items = [str(x).strip() for x in val if str(x).strip()]
            if not items:
                return {"status": "abstain", "answer": "unknown", "scale": ""}
            return {"status": "answered", "answer": items, "scale": scale}
        if isinstance(val, bool):
            ans = "yes" if val else "no"
        elif isinstance(val, (int, float)):
            if not math.isfinite(val):
                return {"status": "invalid_plan", "answer": None, "scale": ""}
            ans = repr(float(val)) if isinstance(val, float) else str(val)
        elif isinstance(val, str):
            ans = val.strip()
        else:
            return {"status": "invalid_plan", "answer": None, "scale": ""}
        if not ans or ans.lower() in ("unknown", "依据不足"):
            return {"status": "abstain", "answer": "unknown", "scale": ""}
        return {"status": "answered", "answer": ans, "scale": scale}

    if isinstance(val, list):
        ans = "；".join(str(x).strip() for x in val if str(x).strip())
    elif val is None:
        ans = ""
    else:
        ans = str(val).strip()
    if not ans:
        return {"status": "invalid_plan", "answer": None, "scale": ""}
    if ans in ("依据不足", "unknown"):
        return {"status": "abstain", "answer": ans, "scale": ""}
    return {"status": "answered", "answer": ans, "scale": ""}


def run_pot(dataset, item, client, codec, runtime, prepared_chunks=None):
    selected = []
    if dataset == "university":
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
        context, selected = pack_ranked(
            ranked, codec, runtime.get("evidence_tokens", 2800)
        )
    else:
        full_text = "\n\n".join(
            ((s.get("title") + "\n") if s.get("title") else "")
            + str(s.get("text") or "")
            for s in item["sources"]
        )
        budget = runtime.get("fullcontext_tokens", 6000)
        context = middle_truncate(full_text, codec, budget)

    user_msg = (
        f"材料：\n{context}\n\n问题：\n{item['question']}"
        if dataset in ("university", "multifieldqa_zh")
        else f"Context:\n{context}\n\nQuestion:\n{item['question']}"
    )
    raw = client.complete(
        "answer",
        POT_PROMPTS[dataset],
        user_msg,
        json_mode=False,
    )
    code = extract_python_code(raw)
    if not code:
        parsed = {
            "status": "invalid_plan",
            "answer": None,
            "scale": "",
            "error": "no_code_block",
        }
    else:
        sandbox = execute_pot_sandbox(
            code, timeout_s=float(runtime.get("pot_timeout_seconds", 5.0))
        )
        parsed = _normalize_pot_result(dataset, sandbox)
    return {
        "id": item["id"],
        "dataset": dataset,
        "method": "pot",
        "question": item["question"],
        "selected": selected,
        "code": code,
        "raw_answer": raw,
        **parsed,
    }
