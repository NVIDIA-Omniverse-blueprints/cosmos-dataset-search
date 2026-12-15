# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two or three concurrent 10/10/10 searches against an explicitly configured API.

Only the standard library is required. Keep the output directory: its saved
operation keys make rerunning after a disconnect safe. Use a new directory for
an intentionally new run. Results may contain private collection identifiers.
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

QUERIES = [
    "Ego vehicle yields to a pedestrian at a crosswalk.",
    "Ego vehicle turns left at an intersection.",
    "Ego vehicle merges into an adjacent lane.",
]
PROTOCOL = dict(
    depth=10,
    pool_size=10,
    judge_per_iteration=10,
    judge_final=10,
    max_trials=9,
    max_unique_reranked=20,
    max_unique_judged=20,
)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Reject redirects to keep API credentials on the configured endpoint."""
        return None


def multi_embedding_matches(body, collection, video_collection):
    """Require the selected collections and complete fixed-branch receipts."""
    if video_collection is None:
        return body.get("multi_embedding") is None
    options = {"video_collection_id": video_collection}
    if body.get("multi_embedding") != options:
        return False
    receipts = body.get("retrieval_receipts") or {}
    for branch, expected_collection, embedding in (
        ("text", collection, "nemotron3_caption"),
        ("video", video_collection, "pyramidal_ce1"),
    ):
        receipt = receipts.get(branch) or {}
        ids = receipt.get("clip_ids") or []
        if (
            receipt.get("collection_id") != expected_collection
            or receipt.get("embedding") != embedding
            or receipt.get("options") != options
            or len(ids) != PROTOCOL["depth"]
            or any(not isinstance(clip, str) or not clip.strip() for clip in ids)
            or len(set(ids)) != len(ids)
        ):
            return False
    return True


def main():
    """Submit a bounded concurrent workload and verify progress, replay and results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8889")
    parser.add_argument("--collection", required=True)
    parser.add_argument(
        "--video-collection",
        help="Aligned pyramidal CE1 collection for multi-embedding",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--query",
        action="append",
        help="Repeat two or three times; defaults to three queries",
    )
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if args.video_collection is not None and not args.video_collection.strip():
        parser.error("--video-collection must not be blank")
    queries = args.query or QUERIES
    base = args.api_url.rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        parser.error(
            "--api-url must be an HTTP(S) URL without credentials/query/fragment"
        )
    if (
        len(queries) not in (2, 3)
        or any(not q.strip() for q in queries)
        or args.timeout < 1
    ):
        parser.error("Provide two or three nonempty queries and a positive timeout")
    origin = f"{parsed.scheme}://{parsed.netloc}"
    prefix = parsed.path.rstrip("/")
    collection = urllib.parse.quote(args.collection, safe="")
    submit_path = f"{prefix}/v1/collections/{collection}/adaptive-search"
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(NoRedirect)

    def save(name, data):
        """Atomically persist acceptance state for safe observation after reconnecting."""
        temporary = output / (name + ".tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(output / name)

    manifest_path = output / "operations.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (
            manifest["api_url"],
            manifest["collection"],
            manifest["queries"],
            manifest.get("video_collection"),
        ) != (
            base,
            args.collection,
            queries,
            args.video_collection,
        ):
            parser.error(
                "Output belongs to another test; choose a new output directory"
            )
    else:
        manifest = {
            "api_url": base,
            "collection": args.collection,
            "video_collection": args.video_collection,
            "queries": queries,
            "keys": [str(uuid4()) for _ in queries],
            "protocol": PROTOCOL,
        }
        save("operations.json", manifest)
    if manifest["protocol"] != PROTOCOL:
        parser.error(
            "Saved protocol differs; reconcile the old run before starting another"
        )

    def request(path, body=None, key=None):
        # Never send a gateway credential to a cross-origin returned status URL.
        """Call the configured API with bounded timeouts and sanitized failures."""
        if not path.startswith("/") or path.startswith("//"):
            raise RuntimeError("API returned an invalid relative job URL")
        headers = {"Content-Type": "application/json"}
        token = os.getenv("ADAPTIVE_ACCEPTANCE_API_KEY")
        if token:
            headers["Authorization"] = "Bearer " + token
        if key:
            headers["Idempotency-Key"] = key
        req = urllib.request.Request(
            origin + path,
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
        )
        start = time.monotonic()
        try:
            response = opener.open(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            payload = response.read()
            try:
                data = json.loads(payload) if payload else {}
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise RuntimeError(
                    f"API returned non-JSON HTTP {response.status}"
                ) from None
            return response.status, data, time.monotonic() - start

    def submit(index):
        """Submit one query using its durable acceptance operation key."""
        body = {
            "query": queries[index],
            "protocol": PROTOCOL,
            "scoring_profile": "production",
        }
        if args.video_collection is not None:
            body["multi_embedding"] = {"video_collection_id": args.video_collection}
        code, job, elapsed = request(submit_path, body, manifest["keys"][index])
        if code != 202:
            raise RuntimeError(
                f"Query {index + 1} submission returned HTTP {code}; saved keys retained"
            )
        return {"request": body, "job": job, "submit_seconds": elapsed}

    print(
        f"Operation keys saved in {manifest_path}; reuse this output after interruption",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=len(queries)) as pool:
        jobs = list(pool.map(submit, range(len(queries))))
    save("submitted.json", jobs)
    replay = submit(0)
    if replay["job"]["job_id"] != jobs[0]["job"]["job_id"]:
        raise RuntimeError("Same-key replay returned a different job")
    max_running = 0
    heartbeat_values = {j["job"]["job_id"]: set() for j in jobs}
    # Preserve previously observed concurrency when resuming observation.
    history = output / "progress.jsonl"
    if history.exists():
        for line in history.read_text().splitlines():
            old = json.loads(line)
            max_running = max(max_running, old["running"])
            for state in old["states"]:
                if state.get("heartbeat_at"):
                    heartbeat_values[state["job_id"]].add(state["heartbeat_at"])
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        states = []
        for job in jobs:
            code, state, _ = request(job["job"]["status_url"])
            if code != 200:
                raise RuntimeError(f"Status returned HTTP {code}; saved jobs retained")
            states.append(state)
            if state.get("heartbeat_at"):
                heartbeat_values[state["job_id"]].add(state["heartbeat_at"])
        running = sum(s["status"] == "running" for s in states)
        max_running = max(max_running, running)
        with history.open("a") as stream:
            stream.write(json.dumps({"running": running, "states": states}) + "\n")
        save("latest.json", states)
        if all(s["status"] in ("completed", "failed", "interrupted") for s in states):
            results = [request(j["job"]["result_url"])[:2] for j in jobs]
            save("results.json", results)
            complete = all(
                code == 200
                and len(body.get("adaptive_ranking", [])) == 10
                and multi_embedding_matches(
                    body, args.collection, args.video_collection
                )
                and all(
                    body.get("protocol", {}).get(k) == 10
                    for k in (
                        "depth",
                        "pool_size",
                        "judge_per_iteration",
                        "judge_final",
                    )
                )
                for code, body in results
            )
            replay = submit(0)
            same = replay["job"]["job_id"] == jobs[0]["job"]["job_id"]
            heartbeats = all(
                s["elapsed_seconds"] < 30 or len(heartbeat_values[s["job_id"]]) > 1
                for s in states
            )
            generated_once = all(
                s.get("progress", {}).get("generated_videos") == 1 for s in states
            )
            summary = {
                "passed": complete
                and max_running == len(queries)
                and same
                and heartbeats
                and generated_once,
                "max_simultaneously_running": max_running,
                "statuses": [s["status"] for s in states],
                "elapsed_seconds": [s["elapsed_seconds"] for s in states],
                "submit_seconds": [j["submit_seconds"] for j in jobs],
                "heartbeat_values_observed": {
                    k: len(v) for k, v in heartbeat_values.items()
                },
                "same_key_replay_passed": same,
                "heartbeat_check_passed": heartbeats,
                "generated_once_per_job": generated_once,
            }
            save("summary.json", summary)
            print(json.dumps(summary, indent=2))
            return 0 if summary["passed"] else 1
        time.sleep(5)
    raise RuntimeError(
        "Observation timed out; jobs may still be running. Reuse saved output to resume"
    )


if __name__ == "__main__":
    raise SystemExit(main())
