"""Deterministic workloads. Each request gets a unique nonce at the START of the prompt, so a
prefix cache can never serve a "cold" measurement."""
from __future__ import annotations
import json, random

CHAT = [
    "Explain why the sky is blue to a curious ten-year-old, then to a physics undergraduate.",
    "I have three days in Kyoto in autumn. Plan an itinerary with reasons for each stop.",
    "Compare renting and buying a home. Which questions should I ask myself before deciding?",
    "What causes inflation, and which tools do central banks have to control it?",
    "Give me a practical plan for learning to run 10 km, starting from no exercise.",
]
CODE = [
    "Write a Python LRU cache with per-entry TTL, thread safety, type hints and pytest tests.",
    "Write a TypeScript debounce and throttle library with full typings and unit tests.",
    "Implement Dijkstra and A* in C++20 on a grid, with a small benchmark main function.",
    "Write a Rust command-line tool that counts word frequencies in files in parallel.",
    "Write a Go HTTP middleware for token-bucket rate limiting per client, with tests.",
]
PROSE = [
    "Write a short story about a lighthouse keeper who receives a letter from the sea.",
    "Write a reflective essay on how cities sound at four in the morning.",
    "Write a story in which two rival clockmakers must repair one clock together.",
    "Write a scene where a translator realises both sides are lying.",
    "Write a short story about the last bookshop on a space station.",
]
STRUCTURED = [
    "Output a JSON array of 60 fictional employees with id, name, email, department, salary and start_date. JSON only.",
    "Output a JSON array of 60 fictional products with sku, name, category, price, stock and rating. JSON only.",
    "Output CSV with 80 rows of fictional sensor data: timestamp, sensor_id, temperature, humidity, status. CSV only.",
    "Output a JSON array of 60 fictional flights with number, origin, destination, departure, arrival and gate. JSON only.",
    "Output a JSON array of 60 fictional books with isbn, title, author, year, genre and pages. JSON only.",
]
SETS = {"chat": CHAT, "code": CODE, "prose": PROSE, "structured": STRUCTURED}
_WORDS = ("system river signal garden market engine paper window theory copper winter bridge number "
          "forest reason harbor method silver planet record valley sample vector circle moment").split()


def prompt(kind: str, i: int, seed: int) -> str:
    """kind is a key of SETS, or 'ctxN' for a synthetic document of about N tokens."""
    rng = random.Random(f"{kind}-{i}-{seed}")
    nonce = f"[request {rng.getrandbits(64):016x}]\n"
    if kind.startswith("ctx"):
        n = int(kind[3:])
        # one common English word is about one token; real counts come from server usage
        body = " ".join(rng.choice(_WORDS) + ("." if j % 12 == 11 else "") for j in range(int(n * 0.9)))
        return f"{nonce}{body}\n\nDescribe the text above in detail, then write an essay inspired by it."
    s = SETS[kind]
    return nonce + s[i % len(s)]


def warm_prefix(kind: str, i: int, seed: int) -> str:
    """Same long document on every call; only the question at the end changes (prefix-cache TTFT)."""
    return prompt(kind, 0, seed).rsplit("\n\n", 1)[0] + f"\n\nQuestion {i}: summarise the text above."


if __name__ == "__main__":
    print(json.dumps({k: prompt(k, 0, 0)[:120] for k in [*SETS, "ctx1024"]}, indent=1))
