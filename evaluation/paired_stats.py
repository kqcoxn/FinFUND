"""Cluster-robust paired bootstrap CIs, cluster randomization tests, and Holm correction."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from math import comb
from pathlib import Path


def connected_university_clusters(qa_rows, ids):
    parent = list(range(len(ids)))
    seen = {}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, q in enumerate(qa_rows):
        for ev in q.get("evidence_list", []):
            title = ev["title"]
            if title in seen:
                parent[find(i)] = find(seen[title])
            else:
                seen[title] = i
    groups = defaultdict(list)
    for i, qid in enumerate(ids):
        groups[find(i)].append(qid)
    return {qid: min(group) for group in groups.values() for qid in group}


def build_cluster_map(dataset, data_path=None):
    if dataset == "university":
        qa = json.loads(
            Path(
                data_path
                or Path(__file__).resolve().parents[1] / "university-dataset/qa.json"
            ).read_text(encoding="utf-8")
        )
        ids = [f"university-{i:04d}" for i in range(len(qa))]
        return connected_university_clusters(qa, ids)
    if not data_path:
        raise ValueError(f"{dataset} requires data_path for cluster mapping")
    text = Path(data_path).read_text(encoding="utf-8").strip()
    rows = (
        json.loads(text)
        if text.startswith("[")
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    if dataset == "finqa":
        return {r["id"]: r["id"].split("/")[0] for r in rows}
    if dataset == "tatqa":
        return {
            q["uid"]: item["table"]["uid"] for item in rows for q in item["questions"]
        }
    if dataset == "multifieldqa_zh":
        return {
            str(r.get("_id") or r.get("id") or f"mfqa-{i:04d}"): hashlib.sha256(
                str(r.get("context") or "").encode("utf-8")
            ).hexdigest()
            for i, r in enumerate(rows)
        }
    raise ValueError("unsupported dataset: " + dataset)


def holm_correction(p_values):
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [0.0] * len(p_values)
    previous = 0.0
    m = len(p_values)
    for rank, (orig_idx, pval) in enumerate(indexed):
        previous = max(previous, min(1.0, (m - rank) * float(pval)))
        adjusted[orig_idx] = previous
    return adjusted


def exact_mcnemar(gain, loss):
    n = gain + loss
    if not n:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(gain, loss) + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def cluster_paired_test(
    ours_scores,
    control_scores,
    clusters,
    *,
    bootstrap_replicates=10000,
    permutation_replicates=100000,
    confidence=0.95,
    seed=42,
    run_permutation=True,
):
    if len(ours_scores) != len(control_scores) or len(ours_scores) != len(clusters):
        raise ValueError("score lists and cluster list must have identical length")
    n = len(ours_scores)
    diffs = [float(a) - float(b) for a, b in zip(ours_scores, control_scores)]

    by_cluster_size = defaultdict(int)
    by_cluster_sum = defaultdict(float)
    for d, cid in zip(diffs, clusters):
        by_cluster_size[cid] += 1
        by_cluster_sum[cid] += d
    sizes = list(by_cluster_size.values())
    totals = list(by_cluster_sum.values())
    g = len(sizes)
    if g < 2:
        raise ValueError("at least 2 clusters are required for cluster inference")

    rng_boot = random.Random(seed)
    boot = []
    for _ in range(bootstrap_replicates):
        idxs = rng_boot.choices(range(g), k=g)
        total_d = sum(totals[i] for i in idxs)
        total_n = sum(sizes[i] for i in idxs)
        boot.append(total_d / total_n)
    boot.sort()
    lo = _quantile(boot, (1.0 - confidence) / 2.0)
    hi = _quantile(boot, (1.0 + confidence) / 2.0)

    increased = sum(d > 1e-12 for d in diffs)
    decreased = sum(d < -1e-12 for d in diffs)
    tied = n - increased - decreased

    result = {
        "n": n,
        "clusters": g,
        "largest_cluster": max(sizes),
        "ours_pct": 100.0 * sum(ours_scores) / n,
        "control_pct": 100.0 * sum(control_scores) / n,
        "delta_pp": 100.0 * sum(diffs) / n,
        "ci95_pp": [100.0 * lo, 100.0 * hi],
        "increased": increased,
        "decreased": decreased,
        "tied": tied,
    }

    if run_permutation:
        rng_perm = random.Random(seed + 1)
        observed = abs(sum(totals))
        extreme = 0
        for _ in range(permutation_replicates):
            permuted = sum((t if rng_perm.getrandbits(1) else -t) for t in totals)
            if abs(permuted) >= observed - 1e-12:
                extreme += 1
        result["cluster_randomization_p"] = (extreme + 1) / (permutation_replicates + 1)
        result["randomization_extreme"] = extreme

    if all(x in (0.0, 1.0) for x in ours_scores) and all(
        x in (0.0, 1.0) for x in control_scores
    ):
        result["mcnemar_question_level_p"] = exact_mcnemar(increased, decreased)

    return result


def compare_scored_files(
    spec_list, *, bootstrap_replicates=10000, permutation_replicates=100000, seed=42
):
    results = []
    for spec in spec_list:
        ours_data = json.loads(Path(spec["ours_scored"]).read_text(encoding="utf-8"))
        ctrl_data = json.loads(Path(spec["control_scored"]).read_text(encoding="utf-8"))
        ours_map = {r["id"]: r["scores"] for r in ours_data["rows"]}
        ctrl_map = {r["id"]: r["scores"] for r in ctrl_data["rows"]}
        order = sorted(ours_map)
        if set(order) != set(ctrl_map):
            raise ValueError(f"question IDs mismatch for comparison {spec['key']}")
        clusters = build_cluster_map(spec["dataset"], spec.get("data_path"))
        metric = spec["metric"]
        stat = cluster_paired_test(
            [ours_map[qid][metric] for qid in order],
            [ctrl_map[qid][metric] for qid in order],
            [clusters[qid] for qid in order],
            bootstrap_replicates=bootstrap_replicates,
            permutation_replicates=permutation_replicates,
            seed=seed,
        )
        results.append(
            {"key": spec["key"], "dataset": spec["dataset"], "metric": metric, **stat}
        )

    if results:
        pvals = [r["cluster_randomization_p"] for r in results]
        for r, hp in zip(results, holm_correction(pvals)):
            r["holm_p"] = hp
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    results = compare_scored_files(
        cfg["comparisons"],
        bootstrap_replicates=cfg.get("bootstrap_replicates", 10000),
        permutation_replicates=cfg.get("permutation_replicates", 100000),
        seed=cfg.get("seed", 42),
    )
    payload = json.dumps(results, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
