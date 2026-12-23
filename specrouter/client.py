"""Closed-loop load generator for an OpenAI-compatible server (vLLM or the mock).

`C` workers share one queue of requests. Each worker sends a request, waits for
the full streamed answer, then takes the next one, so `C` requests are always
in flight. Every request records send time, first-token time, end time and the
token count reported by the server.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict, dataclass, field

import httpx

from .workloads import Request


@dataclass
class Result:
    id: str
    cls: str
    ok: bool
    t_send: float
    t_first: float | None = None
    t_end: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    chunks: int = 0
    text: str = ""
    error: str = ""
    spec: dict | None = None  # per-request acceptance metrics, if the server reports them
    extra: dict = field(default_factory=dict)

    @property
    def ttft(self) -> float | None:
        return None if self.t_first is None else self.t_first - self.t_send

    @property
    def e2e(self) -> float | None:
        return None if self.t_end is None else self.t_end - self.t_send

    @property
    def tpot(self) -> float | None:
        """Mean time per output token after the first one."""
        if self.t_first is None or self.t_end is None or not self.output_tokens or self.output_tokens < 2:
            return None
        return (self.t_end - self.t_first) / (self.output_tokens - 1)

    def row(self) -> dict:
        d = asdict(self)
        d.update(ttft=self.ttft, e2e=self.e2e, tpot=self.tpot)
        return d


async def send_one(client: httpx.AsyncClient, url: str, model: str, req: Request, max_tokens: int) -> Result:
    body = {
        "model": model,
        "messages": req.messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    res = Result(id=req.id, cls=req.cls, ok=False, t_send=time.perf_counter())
    parts: list[str] = []
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=body) as resp:
            if resp.status_code != 200:
                res.error = f"HTTP {resp.status_code}: {(await resp.aread())[:300]!r}"
                return res
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                for choice in chunk.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        if res.t_first is None:
                            res.t_first = time.perf_counter()
                        res.chunks += 1
                        parts.append(piece)
                usage = chunk.get("usage")
                if usage:
                    res.prompt_tokens = usage.get("prompt_tokens")
                    res.output_tokens = usage.get("completion_tokens")
                metrics = chunk.get("metrics")
                if isinstance(metrics, dict) and metrics.get("speculative_decoding"):
                    res.spec = metrics["speculative_decoding"]
        res.t_end = time.perf_counter()
        res.text = "".join(parts)
        res.ok = res.output_tokens is not None
        if not res.ok:
            res.error = "no usage in stream"
    except (httpx.HTTPError, json.JSONDecodeError, asyncio.TimeoutError) as e:
        res.error = f"{type(e).__name__}: {e}"
    return res


async def run_closed_loop(
    url: str, model: str, requests: list[Request], concurrency: int, max_tokens: int, timeout: float = 600.0
) -> tuple[list[Result], float, float]:
    """Run all requests with `concurrency` workers. Returns (results, t_start, t_end)."""
    queue: asyncio.Queue[Request] = asyncio.Queue()
    for r in requests:
        queue.put_nowait(r)
    results: list[Result] = []
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)

    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout), limits=limits) as client:

        async def worker() -> None:
            while True:
                try:
                    req = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                results.append(await send_one(client, url, model, req, max_tokens))

        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(concurrency)))
        t1 = time.perf_counter()
    return results, t0, t1


# --- Prometheus /metrics scraping (speculative decoding counters) ------------

_METRIC_LINE = re.compile(r"^(vllm:spec_decode[a-z_]*?)(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$")


def parse_spec_metrics(text: str) -> dict[str, float]:
    """Sum every `vllm:spec_decode*` counter across labels; drops the `_total` suffix."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _METRIC_LINE.match(line.strip())
        if m and not m.group(1).endswith(("_created", "_bucket", "_sum", "_count")):
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


async def scrape_spec_metrics(url: str) -> dict[str, float]:
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"{url}/metrics")
            return parse_spec_metrics(r.text) if r.status_code == 200 else {}
    except httpx.HTTPError:
        return {}


def acceptance_from_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float | None]:
    """Acceptance rate and mean acceptance length from counter changes over one cell."""

    def d(name: str) -> float:
        return after.get(name, 0.0) - before.get(name, 0.0)

    drafts = d("vllm:spec_decode_num_drafts")
    draft_tokens = d("vllm:spec_decode_num_draft_tokens")
    accepted = d("vllm:spec_decode_num_accepted_tokens")
    return {
        "spec_drafts": drafts,
        "spec_draft_tokens": draft_tokens,
        "spec_accepted_tokens": accepted,
        "acceptance_rate": accepted / draft_tokens if draft_tokens else None,
        "mean_acceptance_length": 1 + accepted / drafts if drafts else None,
    }
