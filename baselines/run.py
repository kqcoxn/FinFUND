"""Run any of the nine comparison baselines on a selected dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

BASE_DIR = Path(__file__).resolve().parent
ROOT = BASE_DIR.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from methods import (  # noqa: E402
    BASELINE_METHODS,
    ChatClient,
    EmbedClient,
    load_items,
    run_bm25,
    run_closed,
    run_dense,
    run_dos,
    run_fincards,
    run_finlongdocagent,
    run_fullcontext,
    run_lightrag,
    run_pot,
)
from methods.common import chunk_sources, make_tokenizer  # noqa: E402

DATASETS = ("finqa", "tatqa", "university", "multifieldqa_zh")
EMBEDDING_METHODS = {"dense", "dos", "finlongdocagent", "lightrag"}


def _validate_url(url_text, name):
    url = urlparse(url_text or "")
    if (
        url.scheme not in ("http", "https")
        or not url.netloc
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        raise ValueError(
            f"{name} must be an HTTP(S) API base without credentials or query parameters"
        )


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("configuration must be a JSON object")
    allowed = {
        "dataset",
        "method",
        "data_path",
        "corpus_path",
        "output_dir",
        "limit",
        "offset",
        "api",
        "embedding",
        "runtime",
    }
    if set(config) - allowed:
        raise ValueError(
            "unknown configuration fields: " + ", ".join(sorted(set(config) - allowed))
        )
    if config.get("dataset") not in DATASETS:
        raise ValueError("invalid dataset")
    if config.get("method") not in BASELINE_METHODS:
        raise ValueError("invalid baseline method")
    for name in ("limit", "offset"):
        value = config.get(name, 1 if name == "limit" else 0)
        if type(value) is not int or value < 0:
            raise ValueError(name + " must be a nonnegative integer")
    for name in ("data_path", "corpus_path", "output_dir"):
        if name in config and not isinstance(config[name], str):
            raise ValueError(name + " must be a path string")
        if config.get(name):
            config[name] = str((path.parent / config[name]).resolve())
    if not config.get("output_dir"):
        config["output_dir"] = str((path.parent / "outputs").resolve())
    api = config.get("api", {})
    if not isinstance(api, dict) or not api.get("model"):
        raise ValueError("api.model is required")
    _validate_url(api.get("base_url", ""), "api.base_url")
    emb = config.get("embedding", {})
    if emb and emb.get("base_url"):
        _validate_url(emb["base_url"], "embedding.base_url")
    runtime = config.get("runtime", {})
    if not isinstance(runtime.get("tokenizer"), str) or not runtime["tokenizer"]:
        raise ValueError("runtime.tokenizer is required")
    return config


def execute_item(
    method, dataset, item, client, codec, runtime, embedder=None, shared=None
):
    shared = shared or {}
    if method == "closed":
        return run_closed(dataset, item, client, codec, runtime)
    if method == "fullcontext":
        return run_fullcontext(dataset, item, client, codec, runtime)
    if method == "bm25":
        return run_bm25(
            dataset, item, client, codec, runtime, prepared_chunks=shared.get("chunks")
        )
    if method == "dense":
        return run_dense(
            dataset,
            item,
            client,
            codec,
            runtime,
            embedder,
            prepared_chunks=shared.get("chunks"),
            prepared_vectors=shared.get("vectors"),
        )
    if method == "dos":
        return run_dos(
            dataset,
            item,
            client,
            codec,
            runtime,
            embedder,
            prepared_chunks=shared.get("chunks"),
            prepared_vectors=shared.get("vectors"),
        )
    if method == "pot":
        return run_pot(
            dataset, item, client, codec, runtime, prepared_chunks=shared.get("chunks")
        )
    if method == "fincards":
        return run_fincards(
            dataset,
            item,
            client,
            codec,
            runtime,
            prepared_chunks=shared.get("chunks"),
        )
    if method == "finlongdocagent":
        return run_finlongdocagent(
            dataset,
            item,
            client,
            codec,
            runtime,
            embedder,
            prepared_chunks=shared.get("chunks"),
            prepared_vectors=shared.get("vectors"),
        )
    if method == "lightrag":
        return run_lightrag(
            dataset,
            item,
            client,
            codec,
            runtime,
            embedder,
            prepared_chunks=shared.get("chunks"),
            prepared_vectors=shared.get("vectors"),
        )
    raise ValueError("unsupported baseline method: " + method)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.example.json")
    )
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=BASELINE_METHODS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate configuration and data; no model downloads or calls",
    )
    args = parser.parse_args(argv)
    config = read_config(args.config.resolve())
    for key in ("dataset", "method", "limit", "offset"):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    limit, offset = config.get("limit", 1), config.get("offset", 0)
    if limit < 0 or offset < 0:
        raise ValueError("limit and offset must be nonnegative")

    items = load_items(
        config["dataset"], config.get("data_path"), config.get("corpus_path")
    )
    chosen = items[offset:] if limit == 0 else items[offset : offset + limit]
    if not chosen:
        raise ValueError("selected question range is empty")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dataset": config["dataset"],
                    "method": config["method"],
                    "available": len(items),
                    "selected": len(chosen),
                    "first_id": chosen[0]["id"],
                    "question": chosen[0]["question"],
                    "model": config["api"]["model"],
                    "calls": 0,
                },
                ensure_ascii=False,
            )
        )
        return 0

    env = config["api"].get("api_key_env", "")
    if env and not os.environ.get(env):
        raise ValueError("set environment variable " + env)

    runtime = config["runtime"]
    codec = make_tokenizer(runtime["tokenizer"])
    method = config["method"]
    embedder = EmbedClient(config["embedding"]) if method in EMBEDDING_METHODS else None

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + "-"
        + uuid.uuid4().hex[:8]
    )
    output = Path(config["output_dir"]) / f"{config['dataset']}-{method}-{run_id}"
    output.mkdir(parents=True)
    source_hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in BASE_DIR.rglob("*.py")
    }
    (output / "run.json").write_text(
        json.dumps(
            {
                "configuration": config,
                "source_sha256": source_hashes,
                "selected_ids": [q["id"] for q in chosen],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    shared = {}
    if config["dataset"] == "university" and method not in ("closed", "fullcontext"):
        cap = (
            runtime.get("dos_chunk_tokens", 100)
            if method == "dos"
            else runtime.get("lightrag_chunk_tokens", 256)
            if method == "lightrag"
            else runtime.get("chunk_tokens", 512)
        )
        shared["chunks"] = chunk_sources(chosen[0]["sources"], codec, chunk_tokens=cap)
        if embedder is not None:
            shared["vectors"] = embedder.embed([c["text"] for c in shared["chunks"]])

    counts = {}
    for index, item in enumerate(chosen, offset):
        directory = output / f"{index:05d}"
        client = ChatClient(config["api"], directory, codec)
        try:
            result = execute_item(
                method,
                config["dataset"],
                item,
                client,
                codec,
                runtime,
                embedder=embedder,
                shared=shared,
            )
        except RuntimeError as exc:
            result = {
                "id": item["id"],
                "dataset": config["dataset"],
                "method": method,
                "question": item["question"],
                "status": "api_error",
                "answer": None,
                "scale": "",
                "error": str(exc),
            }
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            result = {
                "id": item["id"],
                "dataset": config["dataset"],
                "method": method,
                "question": item["question"],
                "status": "invalid_format",
                "answer": None,
                "scale": "",
                "error": str(exc),
            }
        result["request_count"] = len(client.calls)
        (directory / "answer.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        counts[result["status"]] = counts.get(result["status"], 0) + 1
        print(f"{index + 1}: {item['id']} {result['status']}", flush=True)

    (output / "summary.json").write_text(
        json.dumps({"questions": len(chosen), "statuses": counts}, indent=2),
        encoding="utf-8",
    )
    print("Output: " + str(output))
    return (
        1
        if any(s in counts for s in ("api_error", "invalid_format", "invalid_plan"))
        else 0
    )


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print("Error: " + str(exc), file=sys.stderr)
        sys.exit(2)
