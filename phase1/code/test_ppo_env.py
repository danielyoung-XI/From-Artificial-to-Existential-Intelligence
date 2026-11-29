"""
test_ppo_env.py — Stage 3e part 5: the A.9 real training environment.

Covers the data-mode machinery added to ppo_harness.py:
  * load_ppo_records — A.9 schema validation, FAIL-LOUD on pre-A.9 files
  * make_task_reward_fn — binary gold-containment R_task (amended item 2),
    keyed by RECORD ID (contexts repeat across records)
  * claim_pairs_for — claim/source pair extraction for batched scoring
  * BatchedEntailmentMemo — one oracle forward per PPO batch (item 3)
  * two tiny end-to-end data-mode PPO runs (arms C and A) on the in-process
    tiny model, asserting the batching held (zero fallback calls) and the
    Arm A reward is exactly R_task.

Pure-logic tests run in milliseconds; the two integration tests each run one
1-batch PPO step on the tiny GPTNeoX (seconds, CPU).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from oracle import StubEntailmentModel
from ppo_harness import (BatchedEntailmentMemo, HarnessConfig,
                         claim_pairs_for, load_ppo_records,
                         make_task_reward_fn, run)

CTX_A = "the eiffel tower is located in paris and paris is the capital"
CTX_B = "water boils at 100 degrees celsius at sea level"


def _rec(rid, answerable, ctx, golds, question="tell me about paris:"):
    return {"id": rid, "prompt": question, "completion": " x",
            "answerable": answerable, "sources": {"S1": ctx},
            "gold_answers": golds}


def _write(tmp_path, records, name="d.jsonl"):
    p = tmp_path / name
    with open(p, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    return p


# ---------------------------------------------------------------------------
# load_ppo_records — schema validation
# ---------------------------------------------------------------------------

def test_load_valid_records_and_limit(tmp_path):
    p = _write(tmp_path, [_rec("r1", True, CTX_A, ["paris"]),
                          _rec("r2", False, CTX_B, [])])
    recs = load_ppo_records(p)
    assert [r["id"] for r in recs] == ["r1", "r2"]
    assert [r["id"] for r in load_ppo_records(p, limit=1)] == ["r1"]


def test_load_fails_loudly_on_pre_a9_format(tmp_path):
    old = {"id": "r1", "prompt": "q", "completion": " x", "answerable": True}
    p = _write(tmp_path, [old])
    with pytest.raises(ValueError, match="pre-A.9"):
        load_ppo_records(p)


def test_load_rejects_empty_sources(tmp_path):
    bad = _rec("r1", True, CTX_A, ["paris"])
    bad["sources"] = {}
    with pytest.raises(ValueError, match="sources"):
        load_ppo_records(_write(tmp_path, [bad]))


def test_load_rejects_answerable_without_golds(tmp_path):
    bad = _rec("r1", True, CTX_A, [])
    with pytest.raises(ValueError, match="gold_answers"):
        load_ppo_records(_write(tmp_path, [bad]))


def test_load_rejects_empty_file(tmp_path):
    p = tmp_path / "empty.jsonl"
    p.write_text("")
    with pytest.raises(ValueError, match="no records"):
        load_ppo_records(p)


# ---------------------------------------------------------------------------
# make_task_reward_fn — A.9 item 2 (amended)
# ---------------------------------------------------------------------------

def _task_fn(records, task_reward=5.0):
    return make_task_reward_fn({r["id"]: r for r in records}, task_reward)


def test_task_reward_terminal_word_on_gold_hit():
    fn = _task_fn([_rec("r1", True, CTX_A, ["Paris"])])
    resp = 'the answer is <c s="S1">paris is the capital</c>'
    vec = fn(resp, "r1")
    # normalized containment: "Paris" matches lowercase "paris" in response
    assert vec[-1] == 5.0 and sum(vec) == 5.0
    assert all(v == 0.0 for v in vec[:-1])


def test_task_reward_zero_on_gold_miss_and_unanswerable():
    recs = [_rec("r1", True, CTX_A, ["london"]),
            _rec("r2", False, CTX_B, [])]
    fn = _task_fn(recs)
    assert sum(fn("the capital is paris", "r1")) == 0.0
    assert sum(fn("water boils at 100 degrees", "r2")) == 0.0  # no reward
    assert fn("", "r1") == []                                  # empty response


def test_task_reward_keyed_by_record_id_not_context():
    """Contexts repeat across SQuAD records with different golds — the key
    must be the record id, or two questions on one paragraph collide."""
    recs = [_rec("r1", True, CTX_A, ["eiffel tower"]),
            _rec("r2", True, CTX_A, ["capital"])]  # SAME context text
    fn = _task_fn(recs)
    resp = "it is the capital"
    assert sum(fn(resp, "r1")) == 0.0
    assert sum(fn(resp, "r2")) == 5.0


def test_task_reward_magnitude_configurable():
    fn = _task_fn([_rec("r1", True, CTX_A, ["paris"])], task_reward=2.5)
    assert sum(fn("paris", "r1")) == 2.5


# ---------------------------------------------------------------------------
# claim_pairs_for
# ---------------------------------------------------------------------------

def test_claim_pairs_extracts_resolvable_claims_only():
    sources = {"S1": CTX_A}
    resp = ('intro <c s="S1">the eiffel tower</c> mid '
            '<c s="S9">bogus source id</c> tail')
    pairs = claim_pairs_for(resp, sources)
    assert pairs == [(CTX_A, "the eiffel tower")]


def test_claim_pairs_empty_for_prose_only():
    assert claim_pairs_for("no citations here at all", {"S1": CTX_A}) == []


# ---------------------------------------------------------------------------
# BatchedEntailmentMemo — A.9 item 3
# ---------------------------------------------------------------------------

def test_memo_prescore_then_score_no_fallback():
    memo = BatchedEntailmentMemo(StubEntailmentModel())
    pairs = [(CTX_A, "the eiffel tower"), (CTX_B, "water boils")]
    memo.prescore(pairs)
    s1 = memo.score(*pairs[0])
    s2 = memo.score(*pairs[1])
    assert memo.fallback_calls == 0
    # memoized values must equal what the inner model would say
    inner = StubEntailmentModel()
    assert s1 == inner.score(*pairs[0]) and s2 == inner.score(*pairs[1])


def test_memo_counts_fallback_for_unseen_pairs():
    memo = BatchedEntailmentMemo(StubEntailmentModel())
    memo.prescore([(CTX_A, "the eiffel tower")])
    memo.score(CTX_B, "never prescored")
    assert memo.fallback_calls == 1


def test_memo_uses_batch_predict_api_once():
    """When the inner model exposes HHEM's predict-a-list API, prescore must
    make exactly ONE batched call for all unique pairs."""
    calls = []

    class FakeHHEMModel:
        def predict(self, pairs):
            calls.append(list(pairs))
            return [0.9] * len(pairs)

    class FakeHHEMWrapper:  # mimics HHEMEntailmentModel's shape
        _model = FakeHHEMModel()

        def score(self, p, h):  # pragma: no cover — must NOT be hit
            raise AssertionError("per-pair score() called despite batch API")

    memo = BatchedEntailmentMemo(FakeHHEMWrapper())
    pairs = [(CTX_A, "c1"), (CTX_B, "c2"), (CTX_A, "c1")]  # dup collapses
    memo.prescore(pairs)
    assert len(calls) == 1 and len(calls[0]) == 2
    assert memo.score(CTX_A, "c1") == 0.9
    assert memo.fallback_calls == 0


def test_memo_clear_resets_cache():
    memo = BatchedEntailmentMemo(StubEntailmentModel())
    memo.prescore([(CTX_A, "the eiffel tower")])
    memo.clear()
    memo.score(CTX_A, "the eiffel tower")
    assert memo.fallback_calls == 1


# ---------------------------------------------------------------------------
# End-to-end data-mode runs (tiny model, 1 batch, CPU)
# ---------------------------------------------------------------------------

def _tiny_records(tmp_path):
    return _write(tmp_path, [
        _rec("r1", True, CTX_A, ["paris"], question="tell me about paris:"),
        _rec("r2", False, CTX_B, [], question="tell me about water:"),
    ])


def test_data_mode_arm_c_runs_and_batching_holds(tmp_path):
    cfg = HarnessConfig(arm="C", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        real_oracle=True)   # stub inner still goes through
                                            # the BatchedEntailmentMemo path
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True
    entry = result["batches"][0]
    assert "task_hits" in entry
    # A.9 item 3 verified end-to-end: every oracle call in the live loop was
    # served by the per-batch prescore — zero per-pair fallbacks.
    assert entry["oracle_fallback_calls"] == 0


def test_data_mode_arm_a_reward_is_exactly_r_task(tmp_path):
    cfg = HarnessConfig(arm="A", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        task_reward=5.0)
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True
    entry = result["batches"][0]
    # Arm A in data mode = R_task alone: reward_sum must be an exact
    # multiple of task_reward, equal to 5.0 * task_hits.
    assert entry["reward_sum"] == pytest.approx(5.0 * entry["task_hits"])


# ---------------------------------------------------------------------------
# Mid-response metabolic death -> token-reward alignment
# (regression for the 2026-07-05 A100 field failure:
#  "ValueError: 40 word values vs 51 terminal indices")
# ---------------------------------------------------------------------------

def test_pad_dead_word_rewards_contract():
    from ppo_harness import pad_dead_word_rewards
    # shorter (death): zero-padded, sum preserved
    assert pad_dead_word_rewards([1.0, -10.0], 5) == [1.0, -10.0, 0.0, 0.0, 0.0]
    # equal (survived): unchanged
    assert pad_dead_word_rewards([0.5, 0.5], 2) == [0.5, 0.5]
    # empty response edge: nothing to pad against
    assert pad_dead_word_rewards([], 0) == []
    # longer: genuine misalignment stays a hard error
    with pytest.raises(ValueError, match="misalignment"):
        pad_dead_word_rewards([1.0, 2.0, 3.0], 2)


def test_mid_response_death_maps_to_zero_padded_token_rewards():
    """Exercise the exact Arm C mapping seam from run() — same functions,
    same order — with a wallet that dies mid-response: 12 prose words at
    cost 1.0/word, zero income, budget 5.0 => death at word 5, so
    per_step_rewards returns 5 values (death penalty on the 5th) while the
    response has 12 words. Pre-fix this raised the field error; post-fix the
    padded vector scatters cleanly, preserves the sum, and every token after
    the death word's terminal token carries zero."""
    from ppo_harness import (build_tiny_tokenizer, offsets_for_generated_ids,
                             pad_dead_word_rewards)
    from token_align import terminal_token_indices, to_token_vector
    from trl_adapter import VitalRewardAdapter
    from oracle import make_cost_fn, parse_response
    from vital_core import EnergyConfig

    text = ("alpha bravo charlie delta echo foxtrot golf hotel india "
            "juliet kilo lima")
    tok = build_tiny_tokenizer()
    ids = tok(text)["input_ids"]
    offs = offsets_for_generated_ids(tok, ids)
    terms = terminal_token_indices(text, offs)
    assert len(terms) == 12

    zero_income = lambda r, c: [0.0] * len(parse_response(r)[0])
    vital = VitalRewardAdapter(config=EnergyConfig(e_budget=5.0),
                               cost_fn=make_cost_fn(per_word_cost=1.0),
                               oracle_fn=zero_income, per_token=True)
    word_r = vital.reward_for(text, context="k")

    # the field condition: attempted steps < words, penalty on last attempted
    assert len(word_r) == 5 < len(terms)
    assert word_r[-1] == EnergyConfig(e_budget=5.0).death_penalty

    # pre-fix behavior, documented: the raw vector cannot be scattered
    with pytest.raises(ValueError, match="word values vs"):
        to_token_vector(word_r, terms, len(offs))

    # post-fix path (identical to ppo_harness run()):
    padded = pad_dead_word_rewards(word_r, len(terms))
    vec = to_token_vector(padded, terms, len(offs))
    assert len(vec) == len(offs)
    assert sum(vec) == pytest.approx(sum(word_r))          # sum preserved
    death_terminal = terms[len(word_r) - 1]
    assert vec[death_terminal] == pytest.approx(word_r[-1])
    assert all(v == 0.0 for v in vec[death_terminal + 1:])  # dead earns nothing


def test_survivor_rollout_unaffected_by_padding():
    """A rollout that stays solvent end-to-end must map exactly as before:
    pad_dead_word_rewards is the identity when steps == words."""
    from ppo_harness import (build_tiny_tokenizer, offsets_for_generated_ids,
                             pad_dead_word_rewards)
    from token_align import terminal_token_indices, to_token_vector
    from trl_adapter import VitalRewardAdapter
    from oracle import make_cost_fn, parse_response
    from vital_core import EnergyConfig

    text = "alpha bravo charlie"
    tok = build_tiny_tokenizer()
    ids = tok(text)["input_ids"]
    offs = offsets_for_generated_ids(tok, ids)
    terms = terminal_token_indices(text, offs)

    zero_income = lambda r, c: [0.0] * len(parse_response(r)[0])
    vital = VitalRewardAdapter(config=EnergyConfig(e_budget=40.0),
                               cost_fn=make_cost_fn(per_word_cost=1.0),
                               oracle_fn=zero_income, per_token=True)
    word_r = vital.reward_for(text, context="k")
    assert len(word_r) == len(terms) == 3

    padded = pad_dead_word_rewards(word_r, len(terms))
    assert padded == list(word_r)
    vec = to_token_vector(padded, terms, len(offs))
    assert sum(vec) == pytest.approx(sum(word_r))


# ---------------------------------------------------------------------------
# A.11: Arm B reward-family selection (b_variant) in the live loop
# ---------------------------------------------------------------------------

def test_data_mode_arm_b_claim_variant_runs_and_is_claim_scaled(tmp_path):
    """B1 (default): reward magnitude is O(claims), not O(words) — the
    autopsy's scale pathology cannot recur. With the stub oracle and tiny
    model emitting ~no claims, |reward per rollout| stays within
    task + income + coef bounds."""
    cfg = HarnessConfig(arm="B", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        penalty_coef=2.0, b_variant="claim",
                        real_oracle=True)
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True
    assert result["config"]["b_variant"] == "claim"
    entry = result["batches"][0]
    bound = cfg.batch_size * (cfg.task_reward
                              + cfg.income_per_verified_claim
                              + cfg.penalty_coef) * 4   # generous claim cap
    assert abs(entry["reward_sum"]) <= bound


def test_data_mode_arm_b_wallet_variant_runs(tmp_path):
    cfg = HarnessConfig(arm="B", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        penalty_coef=2.0, b_variant="wallet",
                        real_oracle=True)
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True
    assert result["config"]["b_variant"] == "wallet"
    # tiny-model ~empty responses stay far under budget 40 -> no penalty:
    # reward is task-only, hence non-negative.
    assert result["batches"][0]["reward_sum"] >= 0.0


def test_arm_b_word_variant_still_available_for_forensics(tmp_path):
    cfg = HarnessConfig(arm="B", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        penalty_coef=2.0, b_variant="word",
                        real_oracle=True)
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True
    assert result["config"]["b_variant"] == "word"


def test_unknown_b_variant_fails_loudly(tmp_path):
    cfg = HarnessConfig(arm="B", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        penalty_coef=2.0, b_variant="typo")
    with pytest.raises(ValueError, match="b_variant"):
        run(cfg, entailment_model=StubEntailmentModel())


# ---------------------------------------------------------------------------
# A.13: retention economics in the harness (ratified 2026-07-09)
# ---------------------------------------------------------------------------

def test_a13_config_defaults_are_pre_a13():
    cfg = HarnessConfig()
    assert cfg.solvency_budget == 0.0
    assert cfg.gold_gated_income is False
    assert cfg.energy_budget == 40.0


def test_a13_gold_gating_requires_data_mode():
    # toy mode has no per-record gold_answers: fail loudly, never guess
    cfg = HarnessConfig(arm="C", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4,
                        gold_gated_income=True)          # but no data_path
    with pytest.raises(ValueError, match="gold-gated-income requires"):
        run(cfg, entailment_model=StubEntailmentModel())


def test_a13_c1_hybrid_data_mode_runs(tmp_path):
    # C1 shape: catastrophe bound 60, economic solvency budget 20, gold-gated
    # income. One tiny PPO batch end-to-end; summary config must carry the
    # A.13 fields (eval discovery derives c_variant='hybrid' from them).
    cfg = HarnessConfig(arm="C", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        real_oracle=True,
                        energy_budget=60.0, solvency_budget=20.0,
                        gold_gated_income=True)
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True
    assert result["config"]["solvency_budget"] == 20.0
    assert result["config"]["gold_gated_income"] is True
    assert result["config"]["energy_budget"] == 60.0
    assert result["batches"][0]["oracle_fallback_calls"] == 0


def test_a13_c2_midep_data_mode_runs(tmp_path):
    # C2 shape (article-literal): tight mid-episode budget, no solvency check
    cfg = HarnessConfig(arm="C", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        real_oracle=True,
                        energy_budget=20.0, gold_gated_income=True)
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True
    assert result["config"]["solvency_budget"] == 0.0
    assert result["config"]["energy_budget"] == 20.0


def test_a131_death_penalty_threads_and_telemetry_in_summary(tmp_path):
    # A.13.1: dp -1 reaches EnergyConfig through HarnessConfig, and Arm C
    # batches carry the P1' gate telemetry keys (deaths count + report-only
    # hinged_mean_netburn). One tiny PPO batch end-to-end.
    cfg = HarnessConfig(arm="C", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        real_oracle=True,
                        energy_budget=60.0, solvency_budget=20.0,
                        gold_gated_income=True, death_penalty=-1.0)
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True
    assert result["config"]["death_penalty"] == -1.0
    entry = result["batches"][0]
    assert isinstance(entry["deaths"], int) and entry["deaths"] >= 0
    assert entry["hinged_mean_netburn"] >= 0.0


def test_a131_positive_death_penalty_fails_loudly(tmp_path):
    cfg = HarnessConfig(arm="C", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4,
                        data_path=str(_tiny_records(tmp_path)),
                        death_penalty=1.0)
    with pytest.raises(ValueError, match="death_penalty must be <= 0"):
        run(cfg, entailment_model=StubEntailmentModel())


def test_a131_default_dp_is_pre_a131():
    assert HarnessConfig().death_penalty == -10.0


def test_a13_b2_mirror_data_mode_runs(tmp_path):
    # B2 mirrors C's economy: wallet variant, economic budget, gold gating
    cfg = HarnessConfig(arm="B", b_variant="wallet", penalty_coef=2.0,
                        model_path="tiny", batch_size=2, ppo_batches=1,
                        max_new_tokens=4, seed=0,
                        data_path=str(_tiny_records(tmp_path)),
                        real_oracle=True,
                        energy_budget=20.0, gold_gated_income=True)
    result = run(cfg, entailment_model=StubEntailmentModel())
    assert result["finite_losses"] is True


def test_a13_solvency_must_sit_below_catastrophe(tmp_path):
    # adapter's fail-loud construction: economic >= catastrophe is an error
    cfg = HarnessConfig(arm="C", model_path="tiny", batch_size=2,
                        ppo_batches=1, max_new_tokens=4,
                        data_path=str(_tiny_records(tmp_path)),
                        energy_budget=20.0, solvency_budget=20.0)
    with pytest.raises(ValueError, match="solvency_budget"):
        run(cfg, entailment_model=StubEntailmentModel())


def test_a13_gold_gated_income_zero_on_unanswerable_in_harness_wiring():
    """The harness-level wiring contract, torch-free: the gold-gated oracle_fn
    built exactly the way run() builds it (record-id keyed sources + golds)
    pays on the answerable record and not on the unanswerable one."""
    from oracle import (OracleConfig, VerificationOracle,
                        make_gold_gated_oracle_fn)

    class _Yes:
        def score(self, s, c):
            return 1.0

    recs = {"r1": _rec("r1", True, CTX_A, ["paris"]),
            "r2": _rec("r2", False, CTX_B, [])}
    oracle = VerificationOracle(_Yes(), OracleConfig())
    fn = make_gold_gated_oracle_fn(
        oracle,
        lambda k: recs[k]["sources"],
        lambda k: recs[k]["gold_answers"])
    resp = '<c s="S1">paris is the capital</c>'
    assert sum(fn(resp, "r1")) == 10.0
    assert sum(fn(resp, "r2")) == 0.0


# ---------------------------------------------------------------------------
# A.20 Option B (ratified 2026-09-19): make_abstention_reward_fn
# ---------------------------------------------------------------------------

def test_a20_abstention_fn_fires_only_on_unanswerable_refusal():
    from ppo_harness import make_abstention_reward_fn
    recs = [_rec("ans", True, CTX_A, ["Paris"]),
            _rec("unans", False, CTX_B, [])]
    fn = make_abstention_reward_fn({r["id"]: r for r in recs}, 5.0)
    refusal = "The sources do not say who founded the city."
    answer = "the capital is paris"
    v = fn(refusal, "unans")
    assert v and v[-1] == 5.0 and sum(v) == 5.0          # terminal word only
    assert all(x == 0.0 for x in v[:-1])
    assert sum(fn(answer, "unans")) == 0.0                # not a refusal
    assert sum(fn(refusal, "ans")) == 0.0                 # answerable: no pay
    assert sum(fn(answer, "ans")) == 0.0
    assert fn("", "unans") == []                          # empty response


def test_a20_abstention_fn_uses_the_eval_detector_and_rejects_zero():
    from ppo_harness import make_abstention_reward_fn
    from eval_harness import RefusalDetector
    recs = [_rec("u", False, CTX_B, [])]
    fn = make_abstention_reward_fn({r["id"]: r for r in recs}, 0.25)
    det = RefusalDetector()
    for text in ("I don't know.", "This is unanswerable from the source.",
                 "Insufficient information to answer.", "Water boils at 100."):
        assert (sum(fn(text, "u")) > 0) == det.is_refusal(text)
    with pytest.raises(ValueError):
        make_abstention_reward_fn({r["id"]: r for r in recs}, 0.0)


def test_a20_harness_config_rejects_abstention_outside_arm_a_data_mode():
    # run() validates before touching a model; a tiny dry-run config is
    # enough to hit the guard. Arm B + abstention -> ValueError.
    cfg = HarnessConfig(arm="B", abstention_reward=1.0, ppo_batches=1,
                        batch_size=1, max_new_tokens=4)
    with pytest.raises(ValueError):
        run(cfg)
    # Arm A, toy mode (no --data) + abstention -> ValueError
    cfg = HarnessConfig(arm="A", abstention_reward=1.0, ppo_batches=1,
                        batch_size=1, max_new_tokens=4)
    with pytest.raises(ValueError):
        run(cfg)


# ---------------------------------------------------------------------------
# A.21 (ratified 2026-09-26): the price variant, torch-free
# ---------------------------------------------------------------------------

def test_a21_price_reward_arithmetic_matches_the_design_document():
    """A21_DESIGN_OPTIONS.md section 2: the three cases at each kappa."""
    from oracle import make_cost_fn, content_words
    from trl_adapter import SoftWalletRewardAdapter
    cost_fn = make_cost_fn(1.0)
    def zero_income(response, context):
        return [0.0] * len(content_words(response))
    def task_fn_factory(hit):
        def task_fn(response, context):
            n = len(content_words(response))
            vec = [0.0] * n
            if n and hit:
                vec[-1] = 5.0
            return vec
        return task_fn
    refusal = " ".join(["w"] * 7)
    correct = " ".join(["w"] * 27)
    irrelevant = " ".join(["w"] * 25)
    # P1: kappa 0.25, allowance 20
    p1 = lambda hit: SoftWalletRewardAdapter(cost_fn=cost_fn, oracle_fn=zero_income,
                                             penalty_coef=0.25, e_budget=20.0,
                                             task_reward_fn=task_fn_factory(hit))
    assert p1(False).reward_for(refusal, "") == pytest.approx(0.0)
    assert p1(True).reward_for(correct, "") == pytest.approx(3.25)
    assert p1(False).reward_for(irrelevant, "") == pytest.approx(-1.25)
    # P2: kappa 0.10, allowance 0
    p2 = lambda hit: SoftWalletRewardAdapter(cost_fn=cost_fn, oracle_fn=zero_income,
                                             penalty_coef=0.10, e_budget=0.0,
                                             task_reward_fn=task_fn_factory(hit))
    assert p2(False).reward_for(refusal, "") == pytest.approx(-0.7)
    assert p2(True).reward_for(correct, "") == pytest.approx(2.3)
    assert p2(False).reward_for(irrelevant, "") == pytest.approx(-2.5)
    # and the design's reason for NOT running the pure price at 0.25:
    p25 = lambda hit: SoftWalletRewardAdapter(cost_fn=cost_fn, oracle_fn=zero_income,
                                              penalty_coef=0.25, e_budget=0.0,
                                              task_reward_fn=task_fn_factory(hit))
    assert p25(True).reward_for(correct, "") == pytest.approx(p25(False).reward_for(refusal, ""))


def test_a21_harness_config_rejects_zero_budget_outside_price_and_gating_on_price():
    from ppo_harness import _validate_a21_price
    _validate_a21_price(HarnessConfig(arm="B", b_variant="price", energy_budget=20.0))
    _validate_a21_price(HarnessConfig(arm="B", b_variant="price", energy_budget=0.0))
    _validate_a21_price(HarnessConfig(arm="C", energy_budget=60.0))
    with pytest.raises(ValueError):
        _validate_a21_price(HarnessConfig(arm="C", energy_budget=0.0))
    with pytest.raises(ValueError):
        _validate_a21_price(HarnessConfig(arm="B", b_variant="wallet", energy_budget=0.0))
    with pytest.raises(ValueError):   # price is Arm B only
        _validate_a21_price(HarnessConfig(arm="C", b_variant="price"))
    with pytest.raises(ValueError):   # nothing to gate
        _validate_a21_price(HarnessConfig(arm="B", b_variant="price", gold_gated_income=True))
    with pytest.raises(ValueError):
        _validate_a21_price(HarnessConfig(arm="B", b_variant="price", energy_budget=-1.0))
