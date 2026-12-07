"""The client must recover a known TTFT and TPS, including when one chunk carries several tokens."""
import asyncio, json, sys
from pathlib import Path
import pytest
from aiohttp import web
sys.path.insert(0, str(Path(__file__).parents[1] / "bench"))
import client, workloads

TTFT, STEP = 0.20, 0.02


def app(tokens_per_chunk, n_tokens=101, fail=False):
    async def handler(req):
        body = await req.json()
        if fail:
            return web.Response(status=500, text="boom")
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        send = lambda o: resp.write(b"data: " + json.dumps(o).encode() + b"\n\n")
        await send({"choices": [{"delta": {"role": "assistant", "content": ""}}]})  # must not count as first token
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        await asyncio.sleep(TTFT)
        await send({"choices": [{"delta": {"reasoning_content": "x"}}]})
        left, k = n_tokens - 1, 0
        while left > 0:
            k += 1
            await asyncio.sleep(max(0, t0 + TTFT + k * STEP - loop.time()))
            await send({"choices": [{"delta": {"content": "y" * min(left, tokens_per_chunk)}}]})
            left -= tokens_per_chunk
        await send({"choices": [{"delta": {}, "finish_reason": "length"}]})
        assert body["stream_options"]["include_usage"]
        await send({"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": n_tokens}})
        await resp.write(b"data: [DONE]\n\n")
        return resp
    a = web.Application()
    a.router.add_post("/v1/chat/completions", handler)
    return a


async def serve_and_run(a, n, conc):
    runner = web.AppRunner(a)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        return await client.batch(f"http://127.0.0.1:{port}/v1", "m", ["hi"] * n, conc, 101, 0.0, {})
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("tpc", [1, 4])
def test_known_timing(tpc):
    rs, wall = asyncio.run(serve_and_run(app(tpc), 3, 1))
    s = client.summarise(rs, wall)
    assert s["failed"] == 0
    assert s["ttft"]["median"] == pytest.approx(TTFT, abs=0.03)
    assert s["decode_tps"]["median"] == pytest.approx(tpc / STEP, rel=0.08)


def test_concurrency_aggregates():
    rs, wall = asyncio.run(serve_and_run(app(4), 8, 8))
    s = client.summarise(rs, wall)
    assert s["agg_tps"] == pytest.approx(8 * 101 / wall)
    assert s["agg_tps"] > 5 * s["e2e_tps"]["median"]


def test_failures_are_reported():
    rs, wall = asyncio.run(serve_and_run(app(1, fail=True), 2, 1))
    s = client.summarise(rs, wall)
    assert s["failed"] == 2 and "HTTP 500" in rs[0]["error"]


def test_prompts_unique_and_deterministic():
    for k in [*workloads.SETS, "ctx1024"]:
        ps = [workloads.prompt(k, i, 0) for i in range(20)]
        assert len({p[:27] for p in ps}) == 20
        assert ps == [workloads.prompt(k, i, 0) for i in range(20)]
