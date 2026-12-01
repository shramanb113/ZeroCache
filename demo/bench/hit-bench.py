"""Measures how fast ZeroCache answers a cached embedding, and how big the answer is.

It makes one real provider call to fill the cache, then repeats the same
request many times and reports speed. Run a proxy first, then:

    ZEROCACHE_BENCH_KEY=<your provider key> python demo/bench/hit-bench.py \
        --url http://localhost:8080 --provider gemini --model gemini-embedding-001

This client is plain Python, so on a fast machine it can be slower than the
proxy. Treat the requests-per-second figure as a floor, not a ceiling.
"""

import argparse
import http.client
import json
import os
import statistics
import threading
import time
from urllib.parse import urlparse


def post(conn, path, key, body):
    payload = json.dumps(body)
    conn.request(
        "POST",
        path,
        payload,
        {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    response = conn.getresponse()
    data = response.read()
    return response.status, data, dict(response.getheaders())


def worker(host, port, path, key, body, count, out):
    conn = http.client.HTTPConnection(host, port)
    latencies = []
    for _ in range(count):
        started = time.perf_counter()
        status, _, headers = post(conn, path, key, body)
        latencies.append(time.perf_counter() - started)
        if status != 200 or headers.get("x-zerocache-hits") != "1":
            out.append(("bad", status))
    out.append(("ok", latencies))


def percentile(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * p))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--provider", default="gemini")
    ap.add_argument("--model", default="gemini-embedding-001")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 16, 64])
    args = ap.parse_args()

    key = os.environ.get("ZEROCACHE_BENCH_KEY")
    if not key:
        raise SystemExit("set ZEROCACHE_BENCH_KEY to your provider key")
    u = urlparse(args.url)
    host, port = u.hostname, u.port or 80
    path = f"/{args.provider}/v1/embeddings"
    text = f"zerocache benchmark text {time.time_ns()}"
    body = {"model": args.model, "input": [text]}

    conn = http.client.HTTPConnection(host, port)
    status, data, headers = post(conn, path, key, body)
    if status != 200:
        raise SystemExit(f"fill call failed: {status} {data[:200]!r}")
    dims = len(json.loads(data)["data"][0]["embedding"])
    print(f"filled the cache with one {dims}-dimension vector")

    for fmt in ("float", "base64"):
        _, data, _ = post(conn, path, key, {**body, "encoding_format": fmt})
        print(f"response size, encoding_format={fmt}: {len(data):,} bytes")

    print(f"\n{'clients':>8} {'req/s':>9} {'p50 ms':>8} {'p99 ms':>8}")
    for c in args.concurrency:
        per = max(1, args.requests // c)
        out, threads = [], []
        started = time.perf_counter()
        for _ in range(c):
            t = threading.Thread(
                target=worker, args=(host, port, path, key, body, per, out)
            )
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        elapsed = time.perf_counter() - started
        bad = [o for o in out if o[0] == "bad"]
        latencies = [x for o in out if o[0] == "ok" for x in o[1]]
        if bad:
            print(f"{c:>8}  {len(bad)} responses were not cache hits, e.g. {bad[0]}")
        print(
            f"{c:>8} {len(latencies) / elapsed:>9,.0f} "
            f"{statistics.median(latencies) * 1000:>8.2f} "
            f"{percentile(latencies, 0.99) * 1000:>8.2f}"
        )


if __name__ == "__main__":
    main()
