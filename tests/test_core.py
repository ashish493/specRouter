import json

import pytest

from specrouter.analyze import aggregate, break_even, output_match, speedups
from specrouter.client import Result, acceptance_from_delta, parse_spec_metrics
from specrouter.router import Policy, classify
from specrouter.server import build_command, speculative_config
from specrouter.sweep import pick_requests, summarize_cell
from specrouter.workloads import Request, ngram_overlap

METRICS_TEXT = """
# HELP vllm:spec_decode_num_drafts Number of spec decoding drafts.
# TYPE vllm:spec_decode_num_drafts counter
vllm:spec_decode_num_drafts_total{engine="0",model_name="m"} 10.0
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="m"} 40.0
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="m"} 20.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="m",position="0"} 8.0
vllm:spec_decode_num_drafts_created{engine="0",model_name="m"} 1.7e9
vllm:num_requests_running{model_name="m"} 3.0
"""


def test_parse_spec_metrics_sums_and_skips_noise():
    m = parse_spec_metrics(METRICS_TEXT)
    assert m["vllm:spec_decode_num_drafts"] == 10
    assert m["vllm:spec_decode_num_accepted_tokens"] == 20
    assert "vllm:num_requests_running" not in m
    assert not any(k.endswith("_created") for k in m)


def test_acceptance_from_delta():
    before = {"vllm:spec_decode_num_drafts": 10, "vllm:spec_decode_num_draft_tokens": 40, "vllm:spec_decode_num_accepted_tokens": 20}
    after = {"vllm:spec_decode_num_drafts": 30, "vllm:spec_decode_num_draft_tokens": 120, "vllm:spec_decode_num_accepted_tokens": 50}
    a = acceptance_from_delta(before, after)
    assert a["acceptance_rate"] == pytest.approx(30 / 80)
    assert a["mean_acceptance_length"] == pytest.approx(1 + 30 / 20)
    assert acceptance_from_delta({}, {})["acceptance_rate"] is None


def test_result_timing_properties():
    r = Result(id="x", cls="math", ok=True, t_send=0.0, t_first=0.5, t_end=2.5, output_tokens=21)
    assert r.ttft == 0.5 and r.e2e == 2.5 and r.tpot == pytest.approx(0.1)
    assert Result(id="x", cls="math", ok=True, t_send=0, t_first=1, t_end=2, output_tokens=1).tpot is None


def test_speculative_config_fills_draft_model():
    spec = speculative_config("draft", "Qwen/Qwen2.5-0.5B-Instruct")
    assert spec["model"] == "Qwen/Qwen2.5-0.5B-Instruct" and spec["method"] == "draft_model"
    assert speculative_config("off", None) is None
    with pytest.raises(ValueError):
        speculative_config("draft", None)
    with pytest.raises(KeyError):
        speculative_config("nope", None)


def test_build_command_vllm():
    cfg = {"server_args": ["--dtype", "half"], "draft_model": "d"}
    cmd = build_command("vllm", "m", "ngram", 8100, cfg)
    assert cmd[:3] == ["vllm", "serve", "m"] and "--dtype" in cmd
    spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert spec["method"] == "ngram"
    assert "--speculative-config" not in build_command("vllm", "m", "off", 8100, cfg)


def _reqs(n, cls="math"):
    return [Request(id=f"{cls}/{i}", cls=cls, messages=[{"role": "user", "content": str(i)}]) for i in range(n)]


def test_pick_requests_same_for_every_method_and_sized():
    cfg = {"min_requests": 8, "requests_per_slot": 2}
    pool = _reqs(50)
    a = pick_requests(pool, "math", 4, 0, cfg)
    assert [r.id for r in a] == [r.id for r in pick_requests(pool, "math", 4, 0, cfg)]
    assert len(a) == 8 and len(pick_requests(pool, "math", 16, 0, cfg)) == 32
    assert len(pick_requests(pool, "math", 64, 0, cfg)) == 50  # capped by pool


def test_summarize_cell():
    rs = [Result(id=str(i), cls="math", ok=True, t_send=0, t_first=0.1, t_end=1.1, output_tokens=11) for i in range(4)]
    rs.append(Result(id="bad", cls="math", ok=False, t_send=0, error="boom"))
    s = summarize_cell(rs, 0.0, 2.0)
    assert s["n"] == 5 and s["n_ok"] == 4
    assert s["throughput_tok_s"] == pytest.approx(44 / 2)
    assert s["tpot_p50"] == pytest.approx(0.1)


def _cell(method, cls, c, thr, tpot=0.01, rep=0):
    return {"method": method, "cls": cls, "concurrency": c, "repeat": rep, "n": 8, "n_ok": 8,
            "throughput_tok_s": thr, "tpot_p50": tpot, "acceptance_rate": None}


def test_speedups_and_break_even():
    cells = [
        _cell("off", "code_edit", 1, 100), _cell("off", "code_edit", 4, 300), _cell("off", "code_edit", 16, 800),
        _cell("draft", "code_edit", 1, 150), _cell("draft", "code_edit", 4, 330), _cell("draft", "code_edit", 16, 700),
        _cell("draft", "code_edit", 16, 720, rep=1),
    ]
    summary = aggregate(cells)
    sp = speedups(summary)
    by_c = {r["concurrency"]: r["throughput_speedup"] for r in sp}
    assert by_c[1] == pytest.approx(1.5) and by_c[16] == pytest.approx(710 / 800)
    be = break_even(sp)[0]
    assert be["faster_through"] == 4 and be["not_faster_at"] == [16] and be["best_at"] == 1


def test_break_even_none_when_first_level_loses():
    sp = [{"method": "ngram", "cls": "math", "concurrency": 1, "throughput_speedup": 0.9, "tpot_p50_speedup": 1},
          {"method": "ngram", "cls": "math", "concurrency": 4, "throughput_speedup": 1.1, "tpot_p50_speedup": 1}]
    assert break_even(sp)[0]["faster_through"] is None


def test_output_match():
    raw = [
        {"ok": True, "id": "a", "concurrency": 1, "repeat": 0, "method": "off", "text": "x"},
        {"ok": True, "id": "a", "concurrency": 1, "repeat": 0, "method": "ngram", "text": "x"},
        {"ok": True, "id": "b", "concurrency": 1, "repeat": 0, "method": "off", "text": "y"},
        {"ok": True, "id": "b", "concurrency": 1, "repeat": 0, "method": "ngram", "text": "z"},
    ]
    assert output_match(raw) == {"ngram": 0.5}


def test_policy_choose_and_fallback():
    summary = aggregate([_cell("off", "math", 1, 100), _cell("draft", "math", 1, 150),
                         _cell("off", "math", 8, 600), _cell("draft", "math", 8, 500)])
    p = Policy.from_summary(summary)
    assert p.choose("math", 1) == "draft"
    assert p.choose("math", 5) == "draft"      # nearest level at or below 5 is 1
    assert p.choose("math", 32) == "off"       # above the top level, use the top level
    assert p.choose("unknown", 1) == "off"


@pytest.mark.parametrize("text,cls", [
    ("Add type hints.\n\n```python\ndef f(x):\n    return x\n```", "code_edit"),
    ("Read the passage and answer. " + "word " * 200 + "\n\nQuestion: who?", "doc_qa"),
    ("Solve the problem step by step. Tom has 3 apples and buys 4 more.", "math"),
    ("Write a short poem about autumn.", "open_chat"),
])
def test_classify(text, cls):
    assert classify([{"role": "user", "content": text}]) == cls


def test_ngram_overlap():
    assert ngram_overlap("a b c d e f", "a b c d") == 1.0
    assert ngram_overlap("a b c d", "w x y z") == 0.0
    assert ngram_overlap("a b", "a") == 0.0


def test_apply_variant_drops_flag_with_value_and_adds():
    from specrouter.diagnose import apply_variant

    args = ["--dtype", "half", "--generation-config", "vllm", "--enable-foo", "--max-num-batched-tokens", 8192]
    out = apply_variant(args, {"drop": ["--generation-config", "--enable-foo", "--max-num-batched-tokens"],
                               "add": ["--no-async-scheduling"]})
    assert out == ["--dtype", "half", "--no-async-scheduling"]
    assert apply_variant(args, {}) == [str(a) for a in args]


def test_judge_uses_second_half_of_c1():
    from specrouter.diagnose import judge

    fast_then_slow = [0.03, 0.03, 0.11, 0.11]
    assert judge(fast_then_slow, [0.033, 0.034], 1.5)["slow"] is True
    assert judge([0.11, 0.11, 0.032, 0.031], [0.033], 1.5)["slow"] is False
    assert judge([], [0.03], 1.5)["slow"] is None


def test_choose_fix_prefers_original_flags_then_preference_order():
    from specrouter.diagnose import choose_fix

    slow, ok, dead = {"ok": True, "slow": True}, {"ok": True, "slow": False}, {"ok": False}
    assert choose_fix({"as_run": ok, "a": ok}, ["a"])[0] == "as_run"
    assert choose_fix({"as_run": slow, "a": dead, "b": slow, "c": ok, "d": ok}, ["a", "b", "c", "d"])[0] == "c"
    assert choose_fix({"as_run": slow, "a": slow}, ["a"])[0] is None


def test_rate_table_interpolates_and_clamps():
    from specrouter.proxy import RateTable

    t = RateTable({"draft": {"math": {"2": 100.0, "8": 400.0}}})
    assert t.throughput("draft", "math", 2) == 100.0
    assert abs(t.throughput("draft", "math", 4) - 250.0) < 1e-9  # halfway on a log2 scale
    assert t.throughput("draft", "math", 1) == 50.0              # below range: proportional to load
    assert t.throughput("draft", "math", 32) == 400.0            # above range: flat
    assert t.per_request("draft", "math", 8) == 50.0
    assert t.throughput("draft", "open_chat", 2) is None
    assert RateTable(t.to_json()).throughput("draft", "math", 8) == 400.0


def test_picker_router_prefers_faster_method_then_spills_on_load():
    from specrouter.proxy import Backend, Picker, RateTable

    rates = RateTable({"draft": {"code_edit": {"1": 50, "2": 90, "4": 160, "8": 240}},
                       "suffix": {"code_edit": {"1": 80, "2": 150, "4": 260, "8": 300}}})
    d, s = Backend("0:draft", "draft", "u0"), Backend("1:suffix", "suffix", "u1")
    p = Picker([d, s], "router", rates)
    assert p.pick("code_edit") is s
    s.inflight = 7  # suffix at 8 in flight: 300/8 = 37.5 tok/s each, draft at 1: 50
    assert p.pick("code_edit") is d
    assert p.pick("unknown_class") is d  # no rates: least loaded


def test_picker_least_loaded_takes_turns_on_ties():
    from specrouter.proxy import Backend, Picker

    a, b = Backend("0:off", "off", "u0"), Backend("1:off", "off", "u1")
    p = Picker([a, b], "least_loaded")
    first = p.pick("math")
    first.inflight += 1
    assert p.pick("math") is not first


def test_mixed_requests_equal_shares_and_same_for_every_setup():
    from specrouter.live import mixed_requests
    from specrouter.workloads import Request

    measured = {c: [Request(f"{c}-{i}", c, []) for i in range(50)] for c in ("a", "b", "c", "d")}
    cfg = {"min_requests": 8, "requests_per_slot": 4}
    r1 = mixed_requests(measured, ["a", "b", "c", "d"], 4, 0, cfg)
    assert len(r1) == 16 and sorted({r.cls for r in r1}) == ["a", "b", "c", "d"]
    assert all(sum(r.cls == c for r in r1) == 4 for c in "abcd")
    assert [r.id for r in r1] == [r.id for r in mixed_requests(measured, ["a", "b", "c", "d"], 4, 0, cfg)]
    assert [r.id for r in r1] != [r.id for r in mixed_requests(measured, ["a", "b", "c", "d"], 4, 1, cfg)]
