"""GSM8K exact match through the same server and settings as the speed test: catches a fast but broken setup.
The first N test questions, greedy, thinking off. This is a smoke test for damage, not a leaderboard score."""
from __future__ import annotations
import argparse, asyncio, json, math, re, sys, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from client import batch
SRC = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl"
ASK = "\n\nSolve this step by step. End with a line of the form 'ANSWER: <number>'."
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def value(s):
    """The number after the last ANSWER:, else the last number in the text."""
    tail = s.rsplit("ANSWER:", 1)
    m = NUM.findall(tail[1]) if len(tail) == 2 else []
    if m:
        return float(m[0].replace(",", ""))
    m = NUM.findall(s)
    return float(m[-1].replace(",", "")) if m else None


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


async def score(url, model, n, conc, extra):
    cache = Path("/tmp/gsm8k_test.jsonl")
    if not cache.exists():
        cache.write_bytes(urllib.request.urlopen(SRC, timeout=60).read())
    qs = [json.loads(x) for x in cache.read_text().splitlines()[:n]]
    rs, wall = await batch(url, model, [q["question"] + ASK for q in qs], conc, 1024, 0.0, extra)
    gold = [float(q["answer"].split("####")[1].replace(",", "")) for q in qs]
    good = [r["ok"] and value(r["text"]) == g for r, g in zip(rs, gold)]
    lo, hi = wilson(sum(good), n)
    return {"n": n, "correct": sum(good), "accuracy": sum(good) / n, "ci95": [lo, hi], "failed": sum(not r["ok"] for r in rs),
            "truncated": sum(r.get("finish") == "length" for r in rs), "agg_tps": sum(r.get("completion_tokens", 0) for r in rs) / wall,
            "wrong": [i for i, g in enumerate(good) if not g]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1"); ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=16); ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    s = asyncio.run(score(a.url, a.model, a.n, a.concurrency, json.loads(a.extra)))
    Path(a.out).write_text(json.dumps(s))
    print(f"GSM8K {s['correct']}/{s['n']} = {s['accuracy']:.1%} (95% CI {s['ci95'][0]:.1%} to {s['ci95'][1]:.1%}), failed={s['failed']} truncated={s['truncated']}", flush=True)
