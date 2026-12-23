"""Routing proxy: one OpenAI-compatible endpoint in front of several vLLM servers.

    python -m specrouter.proxy --port 8200 --policy router --rates configs/live_rates.json \
        --backend draft=http://127.0.0.1:8101 --backend suffix=http://127.0.0.1:8102

Each backend runs one speculation method (vLLM fixes the method at startup).
Policies:
  router        classify the prompt, then send it to the backend whose measured
                per-request speed for that class, at that backend's current load,
                is highest (rates come from a phase 2 sweep; see `RateTable`)
  least_loaded  fewest requests in flight, ties in turn; ignores the prompt

Every setup in the live study goes through this proxy, so its overhead is the
same for the router and the baselines.

Extra endpoints: GET /stats (requests routed per backend and class, in flight),
POST /reset (zero the routed counts).
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .router import classify


class RateTable:
    """Measured output throughput (tok/s) per method, class and concurrency, from a sweep.

    `per_request(method, cls, n)` estimates how fast one request goes when `n` requests
    share the server: throughput at load n, divided by n. Between measured levels it
    interpolates on a log2 scale; below the lowest level it assumes throughput grows in
    proportion to load, and above the highest level that throughput stays flat.
    """

    def __init__(self, rates: dict[str, dict[str, dict[int, float]]]):
        self.rates = {m: {c: sorted((int(k), float(v)) for k, v in by_c.items()) for c, by_c in by_cls.items()}
                      for m, by_cls in rates.items()}

    @classmethod
    def from_file(cls, path: Path) -> "RateTable":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["rates"])

    @classmethod
    def from_summary(cls, summary: list[dict]) -> "RateTable":
        rates: dict = {}
        for r in summary:
            if r.get("throughput_tok_s"):
                rates.setdefault(r["method"], {}).setdefault(r["cls"], {})[r["concurrency"]] = r["throughput_tok_s"]
        return cls(rates)

    def to_json(self) -> dict:
        return {m: {c: {str(k): v for k, v in pts} for c, pts in by_cls.items()} for m, by_cls in self.rates.items()}

    def throughput(self, method: str, cls: str, n: float) -> float | None:
        pts = self.rates.get(method, {}).get(cls)
        if not pts:
            return None
        if n <= pts[0][0]:
            return pts[0][1] * n / pts[0][0]
        if n >= pts[-1][0]:
            return pts[-1][1]
        for (c0, t0), (c1, t1) in zip(pts, pts[1:]):
            if c0 <= n <= c1:
                w = (math.log2(n) - math.log2(c0)) / (math.log2(c1) - math.log2(c0))
                return t0 + w * (t1 - t0)
        return pts[-1][1]

    def per_request(self, method: str, cls: str, n: int) -> float | None:
        t = self.throughput(method, cls, n)
        return None if t is None else t / n


@dataclass
class Backend:
    name: str
    method: str
    url: str
    inflight: int = 0
    routed: dict[str, int] = field(default_factory=dict)


class Picker:
    def __init__(self, backends: list[Backend], policy: str, rates: RateTable | None = None):
        if policy == "router" and rates is None:
            raise ValueError("router policy needs a rate table")
        if policy not in ("router", "least_loaded"):
            raise ValueError(f"unknown policy {policy!r}")
        self.backends, self.policy, self.rates = backends, policy, rates
        self._turn = itertools.cycle(range(len(backends)))

    def _least_loaded(self, candidates: list[Backend]) -> Backend:
        low = min(b.inflight for b in candidates)
        tied = [b for b in candidates if b.inflight == low]
        if len(tied) == 1:
            return tied[0]
        while True:  # take turns among the tied backends
            b = self.backends[next(self._turn)]
            if b in tied:
                return b

    def pick(self, cls: str) -> Backend:
        if self.policy == "least_loaded":
            return self._least_loaded(self.backends)
        scored = [(self.rates.per_request(b.method, cls, b.inflight + 1), b) for b in self.backends]
        known = [(s, b) for s, b in scored if s is not None]
        if not known:
            return self._least_loaded(self.backends)
        best = max(s for s, _ in known)
        return self._least_loaded([b for s, b in known if s >= best * 0.999])


def create_app(picker: Picker, timeout: float = 900.0) -> FastAPI:
    client = httpx.AsyncClient(timeout=httpx.Timeout(timeout),
                               limits=httpx.Limits(max_connections=1024, max_keepalive_connections=1024))

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        yield
        await client.aclose()

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/v1/models")
    async def models():
        r = await client.get(f"{picker.backends[0].url}/v1/models")
        return Response(r.content, status_code=r.status_code, media_type="application/json")

    @app.get("/stats")
    async def stats():
        return {"policy": picker.policy,
                "backends": [{"name": b.name, "method": b.method, "url": b.url, "inflight": b.inflight,
                              "routed": dict(b.routed)} for b in picker.backends]}

    @app.post("/reset")
    async def reset():
        for b in picker.backends:
            b.routed.clear()
        return {"ok": True}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.body()
        try:
            cls = classify(json.loads(body).get("messages", []))
        except (ValueError, AttributeError):
            return JSONResponse({"error": "bad JSON body"}, status_code=400)
        b = picker.pick(cls)
        b.inflight += 1
        b.routed[cls] = b.routed.get(cls, 0) + 1
        try:
            upstream = await client.send(
                client.build_request("POST", f"{b.url}/v1/chat/completions", content=body,
                                     headers={"content-type": "application/json"}),
                stream=True,
            )
        except httpx.HTTPError as e:
            b.inflight -= 1
            return JSONResponse({"error": f"backend {b.name}: {type(e).__name__}: {e}"}, status_code=502)

        async def relay():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                b.inflight -= 1

        return StreamingResponse(relay(), status_code=upstream.status_code,
                                 media_type=upstream.headers.get("content-type", "text/event-stream"),
                                 headers={"x-specrouter-backend": b.name, "x-specrouter-class": cls})

    return app


def parse_backends(specs: list[str]) -> list[Backend]:
    out = []
    for i, spec in enumerate(specs):
        method, _, url = spec.partition("=")
        if not url:
            raise SystemExit(f"--backend wants METHOD=URL, got {spec!r}")
        out.append(Backend(name=f"{i}:{method}", method=method, url=url.rstrip("/")))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--backend", action="append", required=True, help="METHOD=URL, repeat per backend")
    ap.add_argument("--policy", choices=["router", "least_loaded"], default="router")
    ap.add_argument("--rates", type=Path, help="rate table JSON (from `python -m specrouter.router ... --rates-out`)")
    args = ap.parse_args()
    rates = RateTable.from_file(args.rates) if args.rates else None
    picker = Picker(parse_backends(args.backend), args.policy, rates)
    uvicorn.run(create_app(picker), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
