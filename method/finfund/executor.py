"""Restricted dataflow assignment lowering and deterministic Decimal execution.

No generated Python code is ever executed with eval/exec. Programs are parsed
with ast.parse, verified against an explicit node/operator whitelist, lowered
into bounded sequential computation steps (at most four operations), checked
for source membership and unit/scale compatibility, and evaluated with
60-digit Decimal arithmetic.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from typing import Any

from .data_core import strict_json
from .data_numeric_tools import NUMBER, parse_literal

MAX_ASSIGNMENTS = 12
MAX_OPERATIONS = 4
MAX_AST_NODES = 256
MAX_MAGNITUDE = Decimal("1e30")
VALID_SCALES = ("", "thousand", "million", "billion", "percent")
APPROVED_CONSTANTS = {f"C{i}": Decimal(i) for i in range(13)} | {"C100": Decimal(100)}
FUNCTIONS = {
    "src",
    "q",
    "pct",
    "lookup",
    "difference",
    "multiply",
    "ratio",
    "percentage",
    "relative_change",
    "sum",
    "average",
    "mean",
    "avg",
    "count",
    "len",
    "concat",
    "greater",
    "less",
    "equal",
    "count_greater",
    "count_less",
    "count_equal",
}
ALLOWED_NODES = (
    ast.Expression,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Compare,
    ast.Gt,
    ast.Lt,
    ast.Eq,
    ast.List,
    ast.Tuple,
    ast.Call,
)
SCALE_PATTERNS = (
    ("billion", re.compile(r"\bbillions?\b|\bin\s+billions\b", re.I)),
    ("million", re.compile(r"\bmillions?\b|\bin\s+millions\b", re.I)),
    ("thousand", re.compile(r"\bthousands?\b|\bin\s+thousands\b", re.I)),
)
CURRENCY_RE = re.compile(r"[$€£¥]")
UNIT_SCALE_RE = re.compile(
    r"(?:([$€£¥])\s*)?(\(?-?\d[\d,]*(?:\.\d+)?\)?)(?:\s*(%)|\s+(thousand|million|billion)s?)?",
    re.I,
)


@dataclass
class Quantity:
    kind: str  # "number", "bool", "text", "list"
    value: Any
    unit: str = ""
    scale: str = ""
    percent_display: bool = False
    sources: tuple[str, ...] = ()
    grounded: bool = False


def _parse_json_lenient(raw: str) -> Any:
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        return strict_json(text)
    except ValueError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return strict_json(text[start : end + 1])
        raise


def _norm_decimal(value: Decimal) -> Decimal:
    return value.normalize() if value != 0 else Decimal(0)


def _format_decimal(value: Decimal) -> str:
    val = _norm_decimal(value)
    text = format(val, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def _detect_source_scale(text: str) -> str:
    for scale_name, pattern in SCALE_PATTERNS:
        if pattern.search(text or ""):
            return scale_name
    return ""


def _build_evidence_index(evidence: dict[str, Any], question: str) -> dict[str, Any]:
    """Index source texts, numeric literals (N_j), units, and question numerals."""
    sources_by_id = {s["id"]: s for s in evidence.get("sources", [])}
    header_scale = ""
    for src in evidence.get("sources", []):
        if src.get("kind") == "table_header" or not header_scale:
            sc = _detect_source_scale(src.get("text", ""))
            if sc:
                header_scale = sc

    by_id: dict[str, Quantity] = {}
    by_value: dict[Decimal, list[Quantity]] = {}
    for nid, rec in evidence.get("numbers", {}).items():
        raw = str(rec["raw"])
        val, kind = parse_literal(raw)
        sid = rec["source"]
        src_text = sources_by_id.get(sid, {}).get("text", "")
        unit = "%" if kind == "percent" else ""
        if not unit:
            m_curr = CURRENCY_RE.search(raw)
            if m_curr:
                unit = m_curr.group(0)
            else:
                # Check immediate prefix in source text for currency symbol
                pos = src_text.find(raw)
                if pos > 0 and src_text[pos - 1] in "$€£¥":
                    unit = src_text[pos - 1]
        canon = val / Decimal(100) if kind == "percent" else val
        scale = (
            ""
            if kind == "percent"
            else (_detect_source_scale(src_text) or header_scale)
        )
        qty = Quantity(
            kind="number",
            value=canon,
            unit=unit,
            scale=scale,
            percent_display=(kind == "percent"),
            sources=(sid,),
            grounded=True,
        )
        by_id[nid] = qty
        by_value.setdefault(_norm_decimal(canon), []).append(qty)
        if kind == "percent":
            # Also allow matching the printed percentage mantissa only via explicit src()
            pass

    q_nums: dict[Decimal, Quantity] = {}
    for match in NUMBER.finditer(question or ""):
        try:
            val, kind = parse_literal(match.group(0))
        except ValueError:
            continue
        canon = val / Decimal(100) if kind == "percent" else val
        qty = Quantity(
            kind="number",
            value=canon,
            unit="%" if kind == "percent" else "",
            percent_display=(kind == "percent"),
            sources=(),
            grounded=False,
        )
        q_nums[_norm_decimal(canon)] = qty

    return {
        "sources": sources_by_id,
        "by_id": by_id,
        "by_value": by_value,
        "q_nums": q_nums,
        "header_scale": header_scale,
    }


def _parse_src_call(sid: str, literal: str, index: dict[str, Any]) -> Quantity:
    sources = index["sources"]
    if sid not in sources:
        raise ValueError(f"unknown_source_id:{sid}")
    src_text = sources[sid].get("text", "")
    cleaned = literal.strip()
    if cleaned not in src_text and cleaned.replace(",", "") not in src_text.replace(
        ",", ""
    ):
        raise ValueError(f"literal_absent_from_source:{sid}")
    m = UNIT_SCALE_RE.fullmatch(cleaned)
    if m:
        curr, num_txt, pct, scale_word = m.groups()
        val, kind = parse_literal(num_txt + ("%" if pct else ""))
        is_pct = bool(pct) or kind == "percent"
        canon = val / Decimal(100) if is_pct else val
        scale = (
            ""
            if is_pct
            else (
                (scale_word or "").lower()
                or _detect_source_scale(src_text)
                or index["header_scale"]
            )
        )
        return Quantity(
            kind="number",
            value=canon,
            unit="%" if is_pct else (curr or ""),
            scale=scale,
            percent_display=is_pct,
            sources=(sid,),
            grounded=True,
        )
    return Quantity(kind="text", value=cleaned, sources=(sid,), grounded=True)


def _parse_q_call(literal: str, question: str) -> Quantity:
    cleaned = literal.strip()
    if cleaned not in question and cleaned.replace(",", "") not in question.replace(
        ",", ""
    ):
        raise ValueError("number_absent_from_question")
    val, kind = parse_literal(cleaned)
    is_pct = kind == "percent"
    return Quantity(
        kind="number",
        value=val / Decimal(100) if is_pct else val,
        unit="%" if is_pct else "",
        percent_display=is_pct,
        sources=(),
        grounded=False,
    )


def _check_number(q: Quantity) -> Decimal:
    if q.kind != "number" or not isinstance(q.value, Decimal):
        raise ValueError("numeric_operand_required")
    return q.value


def _check_finite(val: Decimal) -> Decimal:
    if not val.is_finite() or abs(val) >= MAX_MAGNITUDE:
        raise ValueError("invalid_calculation_result")
    return val


def _merge_sources(args: list[Quantity]) -> tuple[str, ...]:
    merged: list[str] = []
    for a in args:
        for sid in a.sources:
            if sid not in merged:
                merged.append(sid)
    return tuple(merged)


def _check_dimensional_pair(op: str, a: Quantity, b: Quantity) -> tuple[str, str]:
    """Reject explicit unit or scale conflicts while tolerating table currency omission."""
    if a.unit and b.unit and a.unit != b.unit:
        raise ValueError("incompatible_quantity_units")
    if a.scale and b.scale and a.scale != b.scale:
        raise ValueError("incompatible_quantity_scales")
    if op in ("add", "difference"):
        return a.unit or b.unit, a.scale or b.scale
    if op in ("ratio", "percentage", "relative_change"):
        a_phys = bool((a.unit and a.unit != "%") or a.scale)
        b_phys = bool((b.unit and b.unit != "%") or b.scale)
        if (
            a_phys
            and not b_phys
            and not (
                a.unit in ("$", "€", "£", "¥")
                and not b.unit
                and not b.scale
                and not a.scale
            )
        ):
            if op != "ratio":
                raise ValueError("percentage_requires_dimensionless_result")
            return a.unit, a.scale
        return "", ""
    return a.unit or b.unit, a.scale or b.scale


def _apply_op(op: str, args: list[Quantity]) -> Quantity:
    sources = _merge_sources(args)
    grounded = any(a.grounded for a in args)

    if op == "lookup":
        if len(args) != 1:
            raise ValueError("invalid_operand_count")
        return args[0]

    if op == "pct":
        if len(args) != 1:
            raise ValueError("invalid_operand_count")
        a = args[0]
        val = _check_number(a)
        if (a.unit and a.unit != "%") or a.scale:
            raise ValueError("percentage_requires_dimensionless_result")
        return Quantity(
            kind="number",
            value=_check_finite(val),
            unit="%",
            scale="",
            percent_display=True,
            sources=sources,
            grounded=grounded,
        )

    if op in (
        "add",
        "difference",
        "multiply",
        "ratio",
        "percentage",
        "relative_change",
    ):
        if len(args) != 2:
            raise ValueError("invalid_operand_count")
        a, b = args
        va, vb = _check_number(a), _check_number(b)
        unit, scale = _check_dimensional_pair(op, a, b)
        if op == "add":
            res = _check_finite(va + vb)
            pct_disp = a.percent_display and b.percent_display
        elif op == "difference":
            res = _check_finite(va - vb)
            pct_disp = a.percent_display and b.percent_display
        elif op == "multiply":
            res = _check_finite(va * vb)
            pct_disp = False
        elif op == "ratio":
            if vb == 0:
                raise ValueError("division_by_zero")
            res = _check_finite(va / vb)
            pct_disp = False
        elif op == "percentage":
            if vb == 0:
                raise ValueError("division_by_zero")
            res = _check_finite(va / vb)
            unit, scale, pct_disp = "%", "", True
        else:  # relative_change
            if vb == 0:
                raise ValueError("division_by_zero")
            res = _check_finite((va - vb) / vb)
            unit, scale, pct_disp = "%", "", True
        return Quantity(
            kind="number",
            value=res,
            unit=unit,
            scale=scale,
            percent_display=pct_disp,
            sources=sources,
            grounded=grounded,
        )

    if op in ("sum", "average"):
        flat = args[0].value if len(args) == 1 and args[0].kind == "list" else args
        if not 1 <= len(flat) <= 12:
            raise ValueError("invalid_operand_count")
        vals = [_check_number(x) for x in flat]
        units = {x.unit for x in flat if x.unit}
        scales = {x.scale for x in flat if x.scale}
        if len(units) > 1:
            raise ValueError("incompatible_quantity_units")
        if len(scales) > 1:
            raise ValueError("incompatible_quantity_scales")
        total = _check_finite(sum(vals, Decimal(0)))
        res = total if op == "sum" else _check_finite(total / Decimal(len(vals)))
        return Quantity(
            kind="number",
            value=res,
            unit=next(iter(units), ""),
            scale=next(iter(scales), ""),
            percent_display=all(x.percent_display for x in flat),
            sources=_merge_sources(flat),
            grounded=any(x.grounded for x in flat),
        )

    if op in ("greater", "less", "equal"):
        if len(args) != 2:
            raise ValueError("invalid_operand_count")
        a, b = args
        va, vb = _check_number(a), _check_number(b)
        _check_dimensional_pair("difference", a, b)
        out = va > vb if op == "greater" else (va < vb if op == "less" else va == vb)
        return Quantity(kind="bool", value=out, sources=sources, grounded=grounded)

    if op in ("count", "len"):
        if len(args) == 1 and args[0].kind == "list":
            items = args[0].value
            return Quantity(
                kind="number",
                value=Decimal(len(items)),
                sources=_merge_sources(items),
                grounded=any(x.grounded for x in items),
            )
        return Quantity(
            kind="number",
            value=Decimal(len(args)),
            sources=sources,
            grounded=grounded,
        )

    if op in ("count_greater", "count_less", "count_equal"):
        if len(args) != 2 or args[0].kind != "list":
            raise ValueError("invalid_operand_count")
        items = args[0].value
        thresh = _check_number(args[1])
        hits = 0
        for item in items:
            v = _check_number(item)
            if (
                (op == "count_greater" and v > thresh)
                or (op == "count_less" and v < thresh)
                or (op == "count_equal" and v == thresh)
            ):
                hits += 1
        return Quantity(
            kind="number",
            value=Decimal(hits),
            sources=_merge_sources(items + [args[1]]),
            grounded=any(x.grounded for x in items),
        )

    if op == "concat":
        items: list[Quantity] = []
        for a in args:
            if a.kind == "list":
                items.extend(a.value)
            else:
                items.append(a)
        return Quantity(
            kind="list",
            value=items,
            sources=_merge_sources(items),
            grounded=any(x.grounded for x in items),
        )

    raise ValueError(f"unsupported_operation:{op}")


def _validate_ast(program: str) -> ast.Module:
    text = program.strip()
    if not text or len(text) > 4096:
        raise ValueError("program_size")
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    try:
        tree = ast.parse(text, mode="exec")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("program_syntax") from exc
    if not 1 <= len(tree.body) <= MAX_ASSIGNMENTS:
        raise ValueError("program_assignment_limit")
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError("program_ast_limit")
    seen: set[str] = set()
    names: list[str] = []
    for stmt in tree.body:
        if (
            not isinstance(stmt, ast.Assign)
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
        ):
            raise ValueError("simple_assignments_only")
        name = stmt.targets[0].id
        if (
            name in seen
            or name in FUNCTIONS
            or name in APPROVED_CONSTANTS
            or name.startswith("__")
        ):
            raise ValueError("assignment_name_or_reassignment")
        calls = {id(n.func) for n in ast.walk(stmt.value) if isinstance(n, ast.Call)}
        for node in ast.walk(stmt.value):
            if not isinstance(node, ALLOWED_NODES):
                raise ValueError("unsupported_program_node")
            if isinstance(node, ast.Call):
                if (
                    not isinstance(node.func, ast.Name)
                    or node.func.id not in FUNCTIONS
                    or node.keywords
                ):
                    raise ValueError("unsupported_program_call")
            if isinstance(node, ast.Constant) and (
                isinstance(node.value, bool)
                or not isinstance(node.value, (str, int, float))
            ):
                raise ValueError("unsupported_program_constant")
            if isinstance(node, ast.Name) and id(node) not in calls:
                if (
                    node.id not in seen
                    and node.id not in APPROVED_CONSTANTS
                    and not re.fullmatch(r"N\d+", node.id)
                ):
                    raise ValueError("undefined_or_forward_variable")
        seen.add(name)
        names.append(name)
    if names[-1] != "answer":
        raise ValueError("answer_must_be_last_assignment")
    return tree


def _eval_node(
    node: ast.AST,
    env: dict[str, Quantity],
    index: dict[str, Any],
    question: str,
    trace: list[dict[str, Any]],
) -> Quantity:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return Quantity(kind="text", value=node.value)
        try:
            dec = Decimal(str(node.value))
        except InvalidOperation as exc:
            raise ValueError("invalid_numeric_literal") from exc
        key = _norm_decimal(dec)
        if key in index["by_value"]:
            return index["by_value"][key][0]
        if key in index["q_nums"]:
            return index["q_nums"][key]
        if dec in (Decimal(0), Decimal(1), Decimal(100)):
            return Quantity(kind="number", value=dec, grounded=False)
        raise ValueError(f"number_absent_from_evidence:{node.value}")

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in APPROVED_CONSTANTS:
            return Quantity(
                kind="number", value=APPROVED_CONSTANTS[node.id], grounded=False
            )
        if node.id in index["by_id"]:
            return index["by_id"][node.id]
        raise ValueError(f"unknown_identifier:{node.id}")

    if isinstance(node, (ast.List, ast.Tuple)):
        elems = [_eval_node(e, env, index, question, trace) for e in node.elts]
        return Quantity(
            kind="list",
            value=elems,
            sources=_merge_sources(elems),
            grounded=any(x.grounded for x in elems),
        )

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand, env, index, question, trace)
        val = _check_number(operand)
        if isinstance(node.op, ast.USub):
            return Quantity(
                kind="number",
                value=-val,
                unit=operand.unit,
                scale=operand.scale,
                percent_display=operand.percent_display,
                sources=operand.sources,
                grounded=operand.grounded,
            )
        return operand

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left, env, index, question, trace)
        right = _eval_node(node.right, env, index, question, trace)
        op_map = {
            ast.Add: "add",
            ast.Sub: "difference",
            ast.Mult: "multiply",
            ast.Div: "ratio",
        }
        op = op_map[type(node.op)]
        if len(trace) >= MAX_OPERATIONS:
            raise ValueError("plan_exceeds_four_steps")
        res = _apply_op(op, [left, right])
        trace.append(
            {
                "index": len(trace),
                "operation": op,
                "kind": res.kind,
                "result": _format_decimal(res.value)
                if res.kind == "number"
                else str(res.value),
                "sources": list(res.sources),
            }
        )
        return res

    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("single_comparison_only")
        left = _eval_node(node.left, env, index, question, trace)
        right = _eval_node(node.comparators[0], env, index, question, trace)
        cmp_map = {ast.Gt: "greater", ast.Lt: "less", ast.Eq: "equal"}
        op = cmp_map[type(node.ops[0])]
        if len(trace) >= MAX_OPERATIONS:
            raise ValueError("plan_exceeds_four_steps")
        res = _apply_op(op, [left, right])
        trace.append(
            {
                "index": len(trace),
                "operation": op,
                "kind": res.kind,
                "result": "yes" if res.value else "no",
                "sources": list(res.sources),
            }
        )
        return res

    if isinstance(node, ast.Call):
        fname = node.func.id  # type: ignore[union-attr]
        if fname == "src":
            if (
                len(node.args) != 2
                or not isinstance(node.args[0], ast.Constant)
                or not isinstance(node.args[1], ast.Constant)
                or not isinstance(node.args[0].value, str)
                or not isinstance(node.args[1].value, str)
            ):
                raise ValueError("invalid_src_call")
            return _parse_src_call(node.args[0].value, node.args[1].value, index)
        if fname == "q":
            if (
                len(node.args) != 1
                or not isinstance(node.args[0], ast.Constant)
                or not isinstance(node.args[0].value, str)
            ):
                raise ValueError("invalid_q_call")
            return _parse_q_call(node.args[0].value, question)

        norm_op = "average" if fname in ("mean", "avg") else fname
        args = [_eval_node(a, env, index, question, trace) for a in node.args]
        if len(trace) >= MAX_OPERATIONS:
            raise ValueError("plan_exceeds_four_steps")
        res = _apply_op(norm_op, args)
        trace.append(
            {
                "index": len(trace),
                "operation": norm_op,
                "kind": res.kind,
                "result": _format_decimal(res.value)
                if res.kind == "number"
                else str(res.value),
                "sources": list(res.sources),
            }
        )
        return res

    raise ValueError("unsupported_program_node")


def _project_output(
    final: Quantity, requested_scale: str, dataset: str
) -> tuple[str, Any, str]:
    """Project evaluated Quantity into final answer and scale conventions."""
    if final.kind == "text":
        text = str(final.value).strip()
        if not text or text.lower() == "unknown":
            return "abstain", "unknown", ""
        return "answered", text, ""

    if final.kind == "list":
        spans = []
        for elem in final.value:
            if elem.kind == "number":
                spans.append(_format_decimal(elem.value))
            elif elem.kind == "bool":
                spans.append("yes" if elem.value else "no")
            else:
                spans.append(str(elem.value).strip())
        spans = [s for s in spans if s]
        if not spans:
            return "abstain", "unknown", ""
        if dataset == "finqa":
            raise ValueError("finqa_requires_scalar_answer")
        return "answered", spans, ""

    if final.kind == "bool":
        return "executed", ("yes" if final.value else "no"), ""

    val: Decimal = final.value
    if dataset == "finqa":
        return "executed", _format_decimal(val), ""

    # TAT-QA scale coordination: reject physical amounts erroneously tagged as percent
    scale = requested_scale
    if scale == "percent" and ((final.unit and final.unit != "%") or final.scale):
        scale = final.scale
    if scale == "percent" or (final.percent_display and not scale):
        scale = "percent"
        val = val * Decimal(100)
    elif not scale and final.scale:
        scale = final.scale
    return "executed", _format_decimal(val), scale


def execute(
    raw: str,
    evidence: dict[str, Any],
    question: str,
    dataset: str = "finqa",
) -> dict[str, Any]:
    """Validate and deterministically execute a restricted dataflow JSON program."""
    obj = _parse_json_lenient(raw)
    if not isinstance(obj, dict) or "program" not in obj:
        raise ValueError("program_fields")
    if dataset == "finqa":
        if set(obj) - {"program", "scale"}:
            raise ValueError("program_fields")
        requested_scale = ""
    else:
        if "scale" not in obj or set(obj) - {"program", "scale"}:
            raise ValueError("program_fields")
        requested_scale = str(obj["scale"])
        if requested_scale not in VALID_SCALES:
            raise ValueError("program_scale")

    program = obj["program"]
    if not isinstance(program, str):
        raise ValueError("program_fields")

    tree = _validate_ast(program)
    index = _build_evidence_index(evidence, question)
    env: dict[str, Quantity] = {}
    trace: list[dict[str, Any]] = []

    with localcontext() as ctx:
        ctx.prec = 60
        for stmt in tree.body:
            assert isinstance(stmt, ast.Assign) and isinstance(
                stmt.targets[0], ast.Name
            )
            env[stmt.targets[0].id] = _eval_node(
                stmt.value, env, index, question, trace
            )

    final = env["answer"]
    status, answer, scale = _project_output(final, requested_scale, dataset)
    return {
        "status": status,
        "answer": answer,
        "scale": scale,
        "trace": trace,
        "source_refs": list(final.sources),
    }
