"""Start each server config, wait until it really answers, benchmark it, stop it, save everything.
usage: run.py CONFIG [CONFIG ...] [--suite ...] [--tag NAME]"""
from __future__ import annotations
import argparse, json, os, signal, subprocess, sys, threading, time, urllib.request
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ROOT", "/content/q4"))
URL = "http://127.0.0.1:8000/v1"
# thinking off, so that the text matches the workload (code, prose, ...) instead of a reasoning trace
EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}


def sh(c):
    return subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()


def answers():
    body = json.dumps({"model": "qwen4", "max_tokens": 16, "temperature": 0, "messages": [{"role": "user", "content": "What is 17+25?"}], **EXTRA}).encode()
    try:
        with urllib.request.urlopen(URL + "/models", timeout=5) as r:
            mid = json.load(r)["data"][0]["id"]
        req = urllib.request.Request(URL + "/chat/completions", body.replace(b'"qwen4"', json.dumps(mid).encode()), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)["choices"][0]["message"].get("content") or "<empty>"
    except Exception:  # noqa: BLE001 - not ready yet
        return None


class Gpu(threading.Thread):
    """Samples memory, power and clock once per second."""
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.on = [], True

    def run(self):
        while self.on:
            v = sh("nvidia-smi --query-gpu=memory.used,power.draw,clocks.sm,temperature.gpu,utilization.gpu --format=csv,noheader,nounits")
            try:
                self.rows.append([time.time(), *map(float, v.split(","))])
            except ValueError:
                pass
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--suite")
    ap.add_argument("--tag", default="main")
    ap.add_argument("--temperature", default="0.0")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--request", default="{}", help="JSON merged over the default request fields of the speed test (sampling, thinking)")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--quality", type=int, default=0, metavar="N", help="also score N GSM8K questions on the same server")
    a = ap.parse_args()
    gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader").replace(" ", "_") or "nogpu"
    out = REPO / "results" / "raw" / gpu / a.tag
    out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for cfg in a.configs:
        log = out / f"{cfg}.server.log"
        t0 = time.time()
        g = Gpu(); g.start()
        with open(log, "w") as f:
            p = subprocess.Popen(["bash", str(REPO / "engines/serve.sh"), cfg], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ans = None
            while p.poll() is None and time.time() - t0 < a.timeout and not (ans := answers()):
                time.sleep(3)
            if not ans:
                bad += 1
                print(f"FAILED {cfg}: exit={p.poll()} after {time.time()-t0:.0f}s\n" + "\n".join(log.read_text(errors='replace').splitlines()[-25:]), flush=True)
                continue
            startup = time.time() - t0
            print(f"READY {cfg} in {startup:.0f}s; sanity 17+25 -> {ans!r}", flush=True)
            meta = {"config": cfg, "gpu": gpu, "startup_s": startup, "sanity": ans, "repo_commit": sh(f"git -C {REPO} rev-parse HEAD"),
                    "driver": sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"), "serve_sh": (REPO / "engines/serve.sh").read_text(),
                    "env": {k: os.environ[k] for k in ("KV", "IDX", "GMU", "CTX", "SEQS", "EXTRA", "NP") if k in os.environ}}
            cmd = [str(ROOT / "client/bin/python"), str(REPO / "bench/client.py"), "--label", cfg, "--out", str(out / f"{cfg}.json"),
                   "--temperature", a.temperature, "--seed", a.seed, "--extra", json.dumps({**EXTRA, **json.loads(a.request)}), "--meta", json.dumps(meta)]
            rc = subprocess.run(cmd + (["--suite", a.suite] if a.suite else [])).returncode
            bad += rc != 0
            if a.quality:
                with urllib.request.urlopen(URL + "/models", timeout=5) as r:
                    mid = json.load(r)["data"][0]["id"]
                bad += subprocess.run([cmd[0], str(REPO / "bench/quality.py"), "--model", mid, "--n", str(a.quality), "--concurrency", os.environ.get("QC", "16"),
                                       "--out", str(out / f"{cfg}.gsm8k.json"), "--extra", json.dumps(EXTRA)]).returncode != 0
        finally:
            g.on = False
            (out / f"{cfg}.gpu.json").write_text(json.dumps({"cols": ["t", "mem_mib", "power_w", "sm_mhz", "temp_c", "util"], "rows": g.rows}))
            for s in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(p.pid, s)
                    p.wait(30)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    pass
            time.sleep(5)
    print("DONE", "failures:", bad, flush=True)
    sys.exit(bool(bad))

if __name__ == "__main__":
    main()
