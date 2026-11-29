"""
test_sft_trainer.py — Stage 3e part 3 tests.

Runs on the from-scratch tiny GPTNeoX (ppo_harness builders, no network).
Covers: record loading + validation, seeded train/val split,
completion-only label masking, left-truncation, collation, deterministic
training, loss decrease on an overfit set, adapter + merged artifacts
(merged loads as a plain HF model and generates), LoRA defaults matching
ppo_harness, refusal probe plumbing, and the CLI end-to-end.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from sft_trainer import build_tiny_model_dir, build_tiny_tokenizer
from sft_trainer import (
    IGNORE_INDEX, SFTConfig, collate, encode_example, eval_loss,
    load_sft_records, main, train, train_val_split)

# ---------------------------------------------------------------------------
# Shared tiny fixtures (module-scoped: the tokenizer takes ~1s to train)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    tokenizer = build_tiny_tokenizer()
    model_dir = build_tiny_model_dir(
        tokenizer, tmp_path_factory.mktemp("tiny_model"))
    return tokenizer, model_dir


def _write_sft_jsonl(path: Path, n_ans: int = 28, n_unans: int = 8) -> Path:
    """Tiny corpus in the real sft_train.jsonl schema, vocabulary drawn from
    the tiny tokenizer's training corpus so encoding is meaningful."""
    rows = []
    for i in range(n_ans):
        rows.append({
            "id": "ans-%d" % i,
            "prompt": "tell me about paris %d:" % i,
            "completion": ' <c s="S1">the eiffel tower is located in paris</c>',
            "answerable": True})
    for i in range(n_unans):
        rows.append({
            "id": "unans-%d" % i,
            "prompt": "according to the source, water %d?" % i,
            "completion": " the source does not say",
            "answerable": False})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------

def test_load_records_and_validation(tmp_path):
    path = _write_sft_jsonl(tmp_path / "sft.jsonl")
    recs = load_sft_records(path)
    assert len(recs) == 36
    assert load_sft_records(path, limit=5) == recs[:5]
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"prompt": "x"}) + "\n")
    with pytest.raises(ValueError):
        load_sft_records(bad)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError):
        load_sft_records(empty)


def test_train_val_split_seeded_and_disjoint():
    recs = [{"id": i} for i in range(100)]
    tr1, va1 = train_val_split(recs, 0.1, seed=3)
    tr2, va2 = train_val_split(recs, 0.1, seed=3)
    assert va1 == va2 and tr1 == tr2
    assert len(va1) == 10 and len(tr1) == 90
    ids = {r["id"] for r in tr1} | {r["id"] for r in va1}
    assert len(ids) == 100                      # disjoint, complete
    _, va3 = train_val_split(recs, 0.1, seed=4)
    assert va3 != va1                            # seed matters


def test_encode_masks_prompt_and_appends_eos(tiny):
    tokenizer, _ = tiny
    e = encode_example(tokenizer, "tell me about paris:",
                       " the capital of france", max_seq_len=128)
    prompt_len = len(tokenizer("tell me about paris:",
                               add_special_tokens=False)["input_ids"])
    assert e["labels"][:prompt_len] == [IGNORE_INDEX] * prompt_len
    tail = e["labels"][prompt_len:]
    assert all(t != IGNORE_INDEX for t in tail)
    assert e["input_ids"][-1] == tokenizer.eos_token_id
    assert e["labels"][-1] == tokenizer.eos_token_id
    assert e["input_ids"][prompt_len:] == tail   # labels == ids on completion


def test_encode_left_truncates_prompt_preserving_completion(tiny):
    tokenizer, _ = tiny
    long_prompt = "tell me about paris and france " * 40
    completion = " water boils at 100 degrees"
    e = encode_example(tokenizer, long_prompt, completion, max_seq_len=48)
    assert len(e["input_ids"]) == 48
    comp_ids = tokenizer(completion, add_special_tokens=False)["input_ids"] \
        + [tokenizer.eos_token_id]
    assert e["input_ids"][-len(comp_ids):] == comp_ids       # completion intact
    prompt_ids = tokenizer(long_prompt, add_special_tokens=False)["input_ids"]
    kept = e["input_ids"][:-len(comp_ids)]
    assert kept == prompt_ids[-len(kept):]                    # END of prompt kept


def test_encode_returns_none_when_completion_does_not_fit(tiny):
    tokenizer, _ = tiny
    e = encode_example(tokenizer, "p", " water boils at 100 degrees " * 10,
                       max_seq_len=16)
    assert e is None


def test_collate_pads_ids_and_ignores_labels(tiny):
    tokenizer, _ = tiny
    a = encode_example(tokenizer, "tell me:", " paris", 64)
    b = encode_example(tokenizer, "tell me about water:",
                       " water boils at 100 degrees celsius", 64)
    batch = collate([a, b], tokenizer.pad_token_id)
    assert batch["input_ids"].shape == batch["labels"].shape \
        == batch["attention_mask"].shape
    la = len(a["input_ids"])
    width = batch["input_ids"].shape[1]
    assert (batch["input_ids"][0, la:] == tokenizer.pad_token_id).all()
    assert (batch["labels"][0, la:] == IGNORE_INDEX).all()
    assert (batch["attention_mask"][0, la:] == 0).all()
    assert batch["attention_mask"][0, :la].sum() == la
    assert width == len(b["input_ids"])


# ---------------------------------------------------------------------------
# Training behavior (tiny model, CPU)
# ---------------------------------------------------------------------------

def _cfg(tmp_path, tiny, **kw):
    _, model_dir = tiny
    data = _write_sft_jsonl(tmp_path / "sft.jsonl")
    base = dict(model_path=model_dir, data_path=str(data),
                out_dir=str(tmp_path / "out"), max_seq_len=96,
                val_fraction=0.25, epochs=2, batch_size=4,
                learning_rate=5e-3, seed=0, device="cpu",
                refusal_probe_n=2, probe_max_new_tokens=8, log_every=1)
    base.update(kw)
    return SFTConfig(**base)


def test_config_validation():
    with pytest.raises(ValueError):
        SFTConfig(val_fraction=0.9).validate()
    with pytest.raises(ValueError):
        SFTConfig(epochs=0).validate()
    with pytest.raises(ValueError):
        SFTConfig(device="mps").validate()
    SFTConfig().validate()


def test_train_loss_decreases_and_artifacts_exist(tmp_path, tiny):
    cfg = _cfg(tmp_path, tiny, epochs=3)
    result = train(cfg)
    assert result["train_loss_last10_mean"] < result["train_loss_first10_mean"]
    out = Path(cfg.out_dir)
    assert (out / "adapter").is_dir()
    assert (out / "merged").is_dir()
    assert (out / "result.json").exists()
    assert (out / "train_log.jsonl").exists()
    events = [json.loads(l) for l in open(out / "train_log.jsonl")]
    kinds = {e["event"] for e in events}
    assert {"start", "step", "epoch_end", "done"} <= kinds
    assert len(result["val_curve"]) == cfg.epochs
    assert result["versions"]["torch"] == torch.__version__
    # only LoRA params train
    assert result["trainable_params"] < result["total_params"] * 0.2


def test_training_is_deterministic(tmp_path, tiny):
    r1 = train(_cfg(tmp_path / "a", tiny, epochs=1))
    r2 = train(_cfg(tmp_path / "b", tiny, epochs=1))
    assert r1["train_loss_first10_mean"] == r2["train_loss_first10_mean"]
    assert r1["train_loss_last10_mean"] == r2["train_loss_last10_mean"]
    assert r1["val_curve"] == r2["val_curve"]
    r3 = train(_cfg(tmp_path / "c", tiny, epochs=1, seed=7))
    assert r3["train_loss_last10_mean"] != r1["train_loss_last10_mean"]


def test_merged_model_loads_plain_and_generates(tmp_path, tiny):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = _cfg(tmp_path, tiny, epochs=1)
    result = train(cfg)
    merged_dir = result["artifacts"]["merged"]
    tok = AutoTokenizer.from_pretrained(merged_dir)
    model = AutoModelForCausalLM.from_pretrained(merged_dir)   # plain HF load
    ids = tok("tell me about paris:", return_tensors="pt")["input_ids"]
    out = model.generate(ids, max_new_tokens=6, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    assert out.shape[1] == ids.shape[1] + 6
    # no peft wrapper on the merged model
    assert "Peft" not in type(model).__name__


def test_merged_equals_adapter_forward(tmp_path, tiny):
    """merge_and_unload must not change the function the model computes."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = _cfg(tmp_path, tiny, epochs=1)
    result = train(cfg)
    tok = AutoTokenizer.from_pretrained(result["artifacts"]["merged"])
    base = AutoModelForCausalLM.from_pretrained(result["model_path_resolved"])
    with_adapter = PeftModel.from_pretrained(base,
                                             result["artifacts"]["adapter"])
    merged = AutoModelForCausalLM.from_pretrained(
        result["artifacts"]["merged"])
    ids = tok("tell me about water:", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        la = with_adapter(ids).logits
        lm = merged(ids).logits
    assert torch.allclose(la, lm, atol=1e-4)


def test_lora_defaults_match_ppo_harness():
    # ppo_harness pulls in the full trl chain; in environments without it
    # (Claude's sandbox) this cross-check skips and runs on the dev machine.
    ppo_harness = pytest.importorskip("ppo_harness")
    s, h = SFTConfig(), ppo_harness.HarnessConfig()
    assert s.lora_r == h.lora_r == 8
    assert s.lora_alpha == 16
    assert s.lora_target == "query_key_value"


def test_refusal_probe_reported(tmp_path, tiny):
    cfg = _cfg(tmp_path, tiny, epochs=1)
    result = train(cfg)
    probe = result["refusal_probe"]
    assert probe["n"] > 0
    assert 0.0 <= probe["refusal_rate"] <= 1.0
    assert len(probe["samples"]) == probe["n"]


def test_eval_loss_empty_val_is_nan(tiny):
    import math
    tokenizer, _ = tiny
    assert math.isnan(eval_loss(None, [], tokenizer.pad_token_id, 4, "cpu"))


def test_skips_overlong_records(tmp_path, tiny):
    tokenizer, model_dir = tiny
    data = tmp_path / "sft.jsonl"
    rows = [{"id": "ok", "prompt": "tell me:", "completion": " paris",
             "answerable": True},
            {"id": "too-long", "prompt": "p",
             "completion": " water boils at 100 degrees " * 20,
             "answerable": True}] * 4
    with open(data, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    cfg = SFTConfig(model_path=model_dir, data_path=str(data),
                    out_dir=str(tmp_path / "out"), max_seq_len=32,
                    val_fraction=0.0, epochs=1, batch_size=2,
                    device="cpu", refusal_probe_n=0)
    result = train(cfg)
    assert result["skipped_overlong"]["train"] == 4
    assert result["n_train"] == 4


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_end_to_end(tmp_path, tiny, capsys):
    _, model_dir = tiny
    data = _write_sft_jsonl(tmp_path / "sft.jsonl")
    out = tmp_path / "cli_out"
    rc = main(["--model-path", model_dir, "--data", str(data),
               "--out-dir", str(out), "--epochs", "1",
               "--batch-size", "4", "--max-seq-len", "96",
               "--val-fraction", "0.25", "--limit", "16",
               "--learning-rate", "5e-3"])
    assert rc == 0
    assert (out / "merged" / "config.json").exists()
    assert "[sft] done" in capsys.readouterr().out
