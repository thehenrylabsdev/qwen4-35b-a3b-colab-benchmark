"""Streaming load generator for any OpenAI-compatible server.

Definitions (docs/METHODOLOGY.md):
  ttft        request sent -> first chunk carrying generated text (reasoning or content)
  decode_tps  (completion_tokens - tokens_in_first_chunk~1) / (t_last - t_first)
  e2e_tps     completion_tokens / (t_last - t_sent)
  agg_tps     sum(completion_tokens) / wall time of the whole batch
Token counts come from the server's `usage`, never from the number of chunks: with speculative
decoding one chunk carries several tokens.
"""
from __future__ import annotations
import argparse, asyncio, json, statistics as st, sys, time
from pathlib import Path
import aiohttp
sys.path.insert(0, str(Path(__file__).parent))
import workloads


async def one(sess, url, model, text, max_tokens, temperature, extra):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}, **extra}
    r = {"ok": False, "chunks": 0, "chars": 0}
    out, usage, first, last = [], None, None, None
    t0 = time.perf_counter()
    try:
        async with sess.post(url + "/chat/completions", json=body) as resp:
            if resp.status != 200:
                r["error"] = f"HTTP {resp.status}: {(await resp.text())[:500]}"
                return r
            async for raw in resp.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                now = time.perf_counter()
                ev = json.loads(data)
                if ev.get("error"):
                    r["error"] = str(ev["error"])[:500]
                    return r
                usage = ev.get("usage") or usage
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    piece = (d.get("reasoning_content") or d.get("reasoning") or "") + (d.get("content") or "")
                    if piece:
                        first = first or now
                        last = now
                        out.append(piece)
                        r["chunks"] += 1
                    if ch.get("finish_reason"):
                        r["finish"] = ch["finish_reason"]
    except Exception as e:  # noqa: BLE001 - a failed request is a result, not a crash
        r["error"] = repr(e)[:500]
        return r
    if not usage or first is None:
        r["error"] = "no usage or no text in stream"
        return r
    n = usage["completion_tokens"]
    r.update(ok=True, t_sent=t0, t_first=first, t_last=last, prompt_tokens=usage["prompt_tokens"], completion_tokens=n,
             cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
             ttft=first - t0, e2e=last - t0, e2e_tps=n / (last - t0),
             decode_tps=(n - 1) / (last - first) if n > 1 and last > first else None,
             chars=sum(map(len, out)), text="".join(out))
    return r


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, round(q * (len(v) - 1)))] if v else None


def summarise(rs, wall):
    ok = [r for r in rs if r["ok"]]
    s = {"n": len(rs), "failed": len(rs) - len(ok), "wall": wall}
    if not ok:
        return s
    for k in ("ttft", "decode_tps", "e2e_tps"):
        v = [r[k] for r in ok if r[k] is not None]
        if v:
            s[k] = {"median": st.median(v), "mean": st.fmean(v), "p05": pct(v, .05), "p95": pct(v, .95),
                    "min": min(v), "max": max(v), "sd": st.stdev(v) if len(v) > 1 else 0.0}
    s["agg_tps"] = sum(r["completion_tokens"] for r in ok) / wall
    s["tokens_per_chunk"] = sum(r["completion_tokens"] for r in ok) / max(1, sum(r["chunks"] for r in ok))
    s["prompt_tokens_median"] = st.median(r["prompt_tokens"] for r in ok)
    s["completion_tokens_median"] = st.median(r["completion_tokens"] for r in ok)
    s["cached_tokens_max"] = max((r["cached_tokens"] or 0) for r in ok)
    return s


async def batch(url, model, texts, conc, max_tokens, temperature, extra):
    sem = asyncio.Semaphore(conc)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=1800), read_bufsize=2**20) as sess:
        async def go(t):
            async with sem:
                return await one(sess, url, model, t, max_tokens, temperature, extra)
        t0 = time.perf_counter()
        rs = await asyncio.gather(*(go(t) for t in texts))
        return rs, time.perf_counter() - t0


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suite", default="chat:1:10:1024,code:1:10:1024,prose:1:10:1024,structured:1:10:1024,"
                    "ctx1024:1:10:256,ctx8192:1:10:256,ctx32768:1:5:256,warm8192:1:5:64,chat:8:32:1024,chat:32:96:1024",
                    help="comma list of workload:concurrency:requests:max_tokens")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", default="{}", help="extra JSON merged into each request")
    ap.add_argument("--meta", default="{}", help="JSON stored with the result (engine, commit, flags)")
    a = ap.parse_args()
    extra = json.loads(a.extra)
    if not a.model:
        async with aiohttp.ClientSession() as s, s.get(a.url + "/models") as r:
            a.model = (await r.json())["data"][0]["id"]
    res = {"label": a.label, "model": a.model, "temperature": a.temperature, "seed": a.seed, "extra": extra,
           "meta": json.loads(a.meta), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": []}
    for item in a.suite.split(","):
        kind, conc, n, mt = item.split(":")
        conc, n, mt = int(conc), int(n), int(mt)
        warm = kind.startswith("warm")
        src = "ctx" + kind[4:] if warm else kind
        mk = workloads.warm_prefix if warm else workloads.prompt
        # warm-up uses another seed: compiles kernels/graphs without seeding the cache for timed prompts
        wu = [mk(src, i, a.seed if warm else a.seed + 10_000) for i in range(1000, 1000 + max(2, conc))]
        await batch(a.url, a.model, wu, conc, min(mt, 256), a.temperature, extra)
        rs, wall = await batch(a.url, a.model, [mk(src, i, a.seed) for i in range(n)], conc, mt, a.temperature, extra)
        s = summarise(rs, wall)
        res["runs"].append({"workload": kind, "concurrency": conc, "max_tokens": mt, "summary": s, "requests": rs})
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res))
        f = lambda k: (s.get(k) or {}).get("median") or float("nan")
        print(f"{a.label:34s} {kind:10s} c={conc:<3d} ttft={f('ttft')*1e3:8.1f}ms decode={f('decode_tps'):7.1f} "
              f"agg={s.get('agg_tps', 0):8.1f} tok/s in={s.get('prompt_tokens_median')} out={s.get('completion_tokens_median')} "
              f"fail={s['failed']}", flush=True)
        for e in {r['error'] for r in rs if not r['ok']}:
            print("   ERROR", e, flush=True)

if __name__ == "__main__":
    asyncio.run(main())
