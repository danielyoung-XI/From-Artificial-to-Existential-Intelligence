# Vital Alignment — Stage 1 Core

Framework-agnostic metabolic core + documented TRL adapter for the Phase 1
experiment described in `../Phase1_Design_Document.md`.

**Status:** Stage 1 complete and verified. 40/40 tests passing (developed and run
in a sandbox before delivery). No GPU, no cloud, no ML dependencies required to
run the tests.

---

## What this is

The novel and error-prone part of the Phase 1 experiment is the *metabolic
bookkeeping* — the Energy Wallet, verification income, the termination cliff, and
the Lagrangian dual (`nu`) update. This package implements and unit-tests that
logic in **pure Python**, in isolation from any machine-learning framework, so it
can be proven correct on a CPU (including an Intel Mac) before any GPU spend.

| File | Role | ML deps? |
|---|---|---|
| `vital_core.py` | The verified metabolic core (wallet, dynamics, NetBurn, rewards, dual) | **None** |
| `test_vital_core.py` | 34 hand-computed unit tests for the core | pytest only |
| `trl_adapter.py` | Bridges the core to HuggingFace TRL PPO; heavy imports deferred | **None to import** |
| `test_trl_adapter.py` | 6 tests for the adapter using pure-Python stubs | pytest only |
| `conftest.py` | Auto-writes results to `test_results/` on every run | stdlib only |

---

## Requirements

- Python 3.9+ (developed on 3.12; the pure core uses only the standard library)
- `pytest` for the test suite

```bash
pip install -r requirements.txt     # just pytest; numpy is NOT required for Stage 1
```

## Run the tests

From this directory:

```bash
pytest -v
```

Every run writes, into `test_results/`:

- `latest.json` — machine-readable summary (counts, per-test status, failures)
- `latest.log`  — human-readable one-line-per-test log
- `history.jsonl` — append-only, one summary line per run (progress over time)

**Workflow with Claude:** after you run `pytest`, just send a short message like
"ran it" — Claude reads `test_results/latest.json` / `latest.log` and responds.
(Claude cannot watch the filesystem between turns, so the ping is what triggers
the read; you never need to paste terminal output.)

---

## How the code maps to the design document (Appendix A)

- **Energy dynamics** `e_{t+1} = e_t - C + V - lambda*e^beta` → `EnergyWallet.step`
- **Termination** (`e_t <= 0`) → `StepResult.alive` / `EpisodeResult.died`
- **NetBurn** `sum C - (E_budget + sum V)` → `net_burn()` / `EpisodeResult.net_burn`
- **Constraint** `NetBurn <= 0` → `constraint_satisfied()`
- **Episode return** `sum R_task - nu*NetBurn (+ death)` → `episode_reward()`
- **Per-token reward** `r_t = R_task - nu*(C - V)` → `per_step_rewards()`
- **Dual ascent** `nu <- max(0, nu + alpha*mean(NetBurn))` → `LagrangianDual.update`
- **Three arms** (Sec 6): `VitalRewardAdapter` (Arm C), `SoftPenaltyRewardAdapter`
  (Arm B steelman), and a documented note for vanilla RLHF (Arm A).

### One structural property worth knowing

In a *single episode*, being **over budget** (NetBurn > 0) and **dying** are the
same event: if the agent survives to the end with a positive wallet, then
`sum_cost - sum_income < E_budget`, which is exactly `NetBurn < 0`. A positive
NetBurn therefore always coincides with termination. This is consistent with the
paper's thesis — running past the budget *is* death, not a payable overdraft —
and it is asserted directly in the tests.

---

## What Stage 1 deliberately does NOT do

- No tokenizer, no model, no FLOP measurement — the adapter takes `cost_fn` and
  `oracle_fn` callables that the training code (Stage 3) supplies.
- No real entailment oracle — that is **Stage 2** (HHEM-2.1-open primary,
  DeBERTa-v3-MNLI cross-check), which will live behind the `OracleFn` interface
  already defined in `trl_adapter.py`.
- No PPO loop — that is **Stage 3** (TRL on a rented A100). The integration
  pseudocode is in `trl_adapter.py` (`_INTEGRATION_SKETCH`).

---

## Next steps

1. **Stage 2 — Oracle:** implement `oracle_fn` as an entailment checker behind the
   `OracleFn` protocol; unit-test on CPU with fixed claim/source pairs.
2. **Stage 3 — Trainer:** assemble the TRL PPO loop, the three arms, and the
   cloud-A100 runner per the design document's run plan (Sec 9).
