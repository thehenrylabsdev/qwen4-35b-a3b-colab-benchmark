import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / "bench"))
import client, report


def test_rows_and_pivot(tmp_path, monkeypatch):
    d = tmp_path / "GPU" / "t"; d.mkdir(parents=True)
    ok = {"ok": True, "completion_tokens": 101, "prompt_tokens": 7, "chunks": 50, "cached_tokens": None, "ttft": .02, "decode_tps": 200., "e2e_tps": 190.}
    s = client.summarise([ok, {"ok": False, "error": "x"}], 2.0)
    (d / "e-x.json").write_text(json.dumps({"seed": 1, "temperature": 0, "meta": {"startup_s": 9}, "runs": [{"workload": "chat", "concurrency": 1, "summary": s}]}))
    (d / "e-x.gpu.json").write_text(json.dumps({"rows": [[0, 2048, 300, 1, 1, 99], [1, 1024, 50, 1, 1, 0]]}))
    (d / "e-x.gsm8k.json").write_text(json.dumps({"correct": 9, "n": 10}))
    monkeypatch.setattr(report, "RAW", tmp_path)
    r, = report.rows()
    assert (r["ttft_ms"], r["decode_tps"], r["agg_tps"], r["failed"], r["peak_mem_gib"], r["mean_power_w"], r["gsm8k"]) == (20., 200., 50.5, 1, 2., 300, "9/10")
    assert report.pivot([r], "ttft_ms") == [["run", "chat c=1"], ["t/e-x", "20"]]
