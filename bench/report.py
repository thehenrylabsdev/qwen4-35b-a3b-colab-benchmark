"""Turn results/raw/<gpu>/<tag>/*.json into tables. usage: report.py [--tags a,b] [--format md|csv]
Prints medians. Every figure in the README comes from this script's output."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
RAW = Path(__file__).resolve().parents[1] / "results" / "raw"
COLS = ["gpu", "tag", "config", "seed", "temperature", "workload", "concurrency", "n", "failed", "ttft_ms", "ttft_p95_ms", "decode_tps",
        "decode_p05", "decode_p95", "agg_tps", "tokens_per_chunk", "prompt_tokens", "completion_tokens", "cached_max", "startup_s", "peak_mem_gib", "mean_power_w", "gsm8k"]


def rows(tags=None):
    for f in sorted(RAW.glob("*/*/*.json")):
        if f.name.endswith((".gpu.json", ".gsm8k.json")) or (tags and f.parent.name not in tags):
            continue
        d = json.loads(f.read_text())
        q, g = f.with_suffix(".gsm8k.json"), f.with_suffix(".gpu.json")
        acc = json.loads(q.read_text()) if q.exists() else None
        smp = json.loads(g.read_text())["rows"] if g.exists() else []
        busy = [r[2] for r in smp if r[5] > 50]
        for r in d["runs"]:
            s = r["summary"]
            t, c = s.get("ttft") or {}, s.get("decode_tps") or {}
            ms = lambda v: None if v is None else round(v * 1e3, 1)
            rd = lambda v, k=1: None if v is None else round(v, k)
            yield dict(zip(COLS, [f.parent.parent.name, f.parent.name, f.stem, d["seed"], d["temperature"], r["workload"], r["concurrency"], s["n"], s["failed"],
                                  ms(t.get("median")), ms(t.get("p95")), rd(c.get("median")), rd(c.get("p05")), rd(c.get("p95")), rd(s.get("agg_tps")),
                                  rd(s.get("tokens_per_chunk"), 2), s.get("prompt_tokens_median"), s.get("completion_tokens_median"), s.get("cached_tokens_max"),
                                  rd(d["meta"].get("startup_s"), 0), rd(max((x[1] for x in smp), default=0) / 1024), rd(sum(busy) / len(busy), 0) if busy else None,
                                  f"{acc['correct']}/{acc['n']}" if acc else None]))


def pivot(rs, metric):
    """One row per tag/config, one column per workload."""
    cols = list(dict.fromkeys((r["workload"], r["concurrency"]) for r in rs))
    out = [["run", *(f"{w} c={c}" for w, c in cols)]]
    for k in dict.fromkeys((r["tag"], r["config"]) for r in rs):
        v = {(r["workload"], r["concurrency"]): r[metric] for r in rs if (r["tag"], r["config"]) == k}
        out.append(["/".join(k), *("" if v.get(c) is None else f"{v[c]:,.0f}" for c in cols)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags"); ap.add_argument("--format", default="md", choices=["md", "csv"])
    a = ap.parse_args()
    rs = list(rows(a.tags.split(",") if a.tags else None))
    if a.format == "csv":
        w = csv.DictWriter(sys.stdout, COLS); w.writeheader(); w.writerows(rs)
        return
    for title, m in (("TTFT, median ms", "ttft_ms"), ("Decode per request, median tok/s", "decode_tps"), ("Aggregate tok/s", "agg_tps")):
        t = pivot(rs, m)
        print(f"\n{title}\n")
        print("| " + " | ".join(t[0]) + " |\n|" + "---|" * len(t[0]))
        for r in t[1:]:
            print("| " + " | ".join(r) + " |")
    bad = [r for r in rs if r["failed"]]
    print("\nFailed requests:", sum(r["failed"] for r in bad), *(f"\n- {r['tag']}/{r['config']} {r['workload']} c={r['concurrency']}: {r['failed']}/{r['n']}" for r in bad))
    print("GSM8K:", {f"{r['tag']}/{r['config']}": r["gsm8k"] for r in rs if r["gsm8k"]})

if __name__ == "__main__":
    main()
