"""Fake OpenAI-compatible streaming server for testing the pipeline without a GPU.

Simulates the shape of speculative decoding, not its real behaviour:
per-token time grows with in-flight requests, and speculation emits several
tokens per step at an acceptance rate that depends on the prompt type.
Never quote numbers from this server: they only exercise the code paths.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

BASE_STEP_S = 0.004      # one decode step with one request in flight
LOAD_PENALTY = 0.06      # extra step time per additional in-flight request
SPEC_COST = {"off": 0.0, "ngram": 0.05, "draft": 0.35, "suffix": 0.05}  # verify/draft overhead per step
K = {"off": 0, "ngram": 4, "draft": 4, "suffix": 8}


def acceptance(method: str, prompt: str) -> float:
    copyable = "```" in prompt or "Passage:" in prompt
    if method in ("ngram", "suffix"):
        return 0.6 if copyable else 0.08
    if method == "draft":
        return 0.55
    return 0.0


def create_app(method: str) -> FastAPI:
    app = FastAPI()
    state = {"inflight": 0, "drafts": 0, "draft_tokens": 0, "accepted": 0}

    @app.get("/health")
    async def health():
        return PlainTextResponse("ok")

    @app.get("/v1/models")
    async def models():
        return JSONResponse({"object": "list", "data": [{"id": f"mock-{method}", "object": "model"}]})

    @app.get("/metrics")
    async def metrics():
        lines = [
            f'vllm:spec_decode_num_drafts_total{{model_name="mock"}} {state["drafts"]}',
            f'vllm:spec_decode_num_draft_tokens_total{{model_name="mock"}} {state["draft_tokens"]}',
            f'vllm:spec_decode_num_accepted_tokens_total{{model_name="mock"}} {state["accepted"]}',
        ]
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        prompt = " ".join(m["content"] for m in body["messages"])
        max_tokens = int(body.get("max_tokens", 128))
        rng = random.Random(hash(prompt) & 0xFFFFFFFF)
        n_out = rng.randint(max_tokens // 2, max_tokens)
        p_accept = acceptance(method, prompt)
        k = K[method]

        async def stream():
            state["inflight"] += 1
            try:
                created = int(time.time())
                await asyncio.sleep(0.002 * len(prompt.split()) ** 0.5)  # prefill
                emitted = 0
                while emitted < n_out:
                    step = BASE_STEP_S * (1 + LOAD_PENALTY * (state["inflight"] - 1)) * (1 + SPEC_COST[method])
                    await asyncio.sleep(step)
                    accepted = 0
                    if k:
                        while accepted < k and rng.random() < p_accept:
                            accepted += 1
                        state["drafts"] += 1
                        state["draft_tokens"] += k
                        state["accepted"] += accepted
                    n = min(1 + accepted, n_out - emitted)
                    emitted += n
                    chunk = {"id": "mock", "object": "chat.completion.chunk", "created": created, "model": f"mock-{method}",
                             "choices": [{"index": 0, "delta": {"content": " tok" * n}, "finish_reason": None}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                usage = {"prompt_tokens": len(prompt.split()), "completion_tokens": n_out,
                         "total_tokens": len(prompt.split()) + n_out}
                yield f"data: {json.dumps({'id': 'mock', 'choices': [], 'usage': usage})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                state["inflight"] -= 1

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--method", default="off", choices=sorted(K))
    args = ap.parse_args()
    uvicorn.run(create_app(args.method), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
