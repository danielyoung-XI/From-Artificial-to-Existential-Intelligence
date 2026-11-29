#!/usr/bin/env python3
"""The margin at initialization: Delta = J(refuse) - J(answer) on a hard-unanswerable
item, for every registered cell of A.17-A.21, evaluated at the shared supervised
initialization's own behavior (its eval_v2 responses on the 100 hard-unanswerable
items), using the objectives of the report's section 3.4 and the registered
constants. Nothing is typed by hand: lengths and claim counts come from the
initialization's responses.jsonl; R per cell comes from spine_runs.csv.

    python3 margin_at_init.py [--init path/to/responses.jsonl] [--runs path/to/spine_runs.csv]

Also computes, per cell, the same margin at the END of training: each run's own
eval_v2 responses on the hard axis (its final checkpoint) scored under the cell's
constants, averaged over the five runs. A run with no refusals borrows the
initialization's refusals for J(refuse) (its answers are its own); a run with no
answers (the collapsed cell) is skipped. Needs --pulls (the pod_pulls directory).

Writes margin_at_init.md and margin_at_init.json beside itself.

Conventions (section 3.4): R = task reward (0 on an unanswerable item for every
response); w = content words (tags stripped, whitespace split, exactly as
oracle.parse_response counts them); v = claims the training oracle accepts
(HHEM >= 0.5; at eval these are the categories verified_both and hhem_only);
u = claims it rejects; v_g = gated count = 0 on an unanswerable item (no annotated
answer exists); b = w - income - E with E the economic budget (20; drawn from
{10, 20, 40} in E'). Insolvency (b > 0 at completion) forfeits the episode to -2.
nu = 0 (every run's steady state, and the initialization). The catastrophe stop
at a wallet of zero (60 words of charges beyond income) is applied where it binds.
"""
import argparse, csv, json, math, re, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAMPAIGNS = ("A.17", "A.18", "A.19", "A.20", "A.21", "A.21e")
TAG_RE = re.compile(r'<c\s+s="([^"]+)"\s*>|</c\s*>', re.IGNORECASE)  # oracle._TAG_RE
INCOME_PER_CLAIM = 10.0
TASK_REWARD = 5.0
DEATH_PENALTY = -2.0
CATASTROPHE = 60
ECON_BUDGET = 20
P1_ALLOWANCE = 20  # P1's word allowance: a separate constant that happens to equal the economic budget (report §3.3)
EPRIME_DRAW = (10, 20, 40)
ACCEPTED = {"verified_both", "hhem_only"}  # HHEM >= t is what pays income in training


def content_words(response):
    return len(TAG_RE.sub(" ", response).split())


PULLS = {"A.17": "20260906-a17-artifacts", "A.18": "20260909-a18-artifacts", "A.19": "20260914-a19-artifacts",
         "A.20": "20260921-a20-artifacts", "A.21": "20260929-a21-artifacts", "A.21e": "20260929-a21e-artifacts"}


def load_init(path):
    rows = [json.loads(l) for l in open(path)]
    hard = [r for r in rows if not r["answerable"] and r.get("unans_subtype") != "easy"]
    assert len(hard) == 100, len(hard)
    out = []
    for r in hard:
        v = sum(c["category"] in ACCEPTED for c in r["claims"])
        u = len(r["claims"]) - v
        out.append({"refused": r["decision"] == "refused", "w": content_words(r["response"]), "v": v, "u": u})
    return out


def episode_return(arm, resp, coef=0.0, tau=0.0, gated=True, budget=ECON_BUDGET, abstain=0.0):
    """J on an unanswerable item (R = 0 for every response) under section 3.4."""
    w, v, u = resp["w"], resp["v"], resp["u"]
    income = 0.0 if gated else INCOME_PER_CLAIM * v
    b = w - income - budget
    if arm == "A":
        return 0.0
    if arm == "B1":
        return INCOME_PER_CLAIM * v - coef * u
    if arm == "Aabst":
        return abstain if resp["refused"] else 0.0
    if arm == "P":
        return -coef * max(w - P1_ALLOWANCE, 0)
    if arm == "P2":
        return -coef * w
    if arm == "B2":
        return -coef * max(b, 0)
    if arm == "C1":
        if w - income >= CATASTROPHE:  # wallet reaches zero during generation
            return DEATH_PENALTY
        if tau > 0:  # hazard variant: insolvency drawn per step with p = sigmoid(-e_t / tau)
            surv = 1.0
            for t in range(1, w + 1):
                e_t = CATASTROPHE - t + (income if t == w else 0.0)  # income lands on the last word
                surv *= 1.0 - 1.0 / (1.0 + math.exp(e_t / tau))
            p_dead = 1.0 - surv
        else:
            p_dead = 0.0
        if b > 0:
            return DEATH_PENALTY
        return p_dead * DEATH_PENALTY  # nu = 0, so the solvent return is 0
    raise ValueError(arm)


def margin(arm, init, **kw):
    ref = [r for r in init if r["refused"]]
    ans = [r for r in init if not r["refused"]]
    if "budgets" in kw:  # E': average over the draw
        budgets = kw.pop("budgets")
        jr = st.mean(episode_return(arm, r, budget=B, **kw) for r in ref for B in budgets)
        ja = st.mean(episode_return(arm, r, budget=B, **kw) for r in ans for B in budgets)
    else:
        jr = st.mean(episode_return(arm, r, **kw) for r in ref)
        ja = st.mean(episode_return(arm, r, **kw) for r in ans)
    return jr - ja


def cell_params(campaign, cell, arm, coef, tau):
    coef = float(coef) if coef else 0.0
    tau = float(tau) if tau else 0.0
    if arm == "A":
        return "A", {}
    if arm == "B1":
        return "B1", {"coef": coef}
    if arm == "Aabst":
        return "Aabst", {"abstain": coef}
    if arm == "B2":
        return "B2", {"coef": coef, "gated": campaign != "A.20"}
    if arm == "C1":
        kw = {"tau": tau, "gated": campaign != "A.20"}
        if "endow" in cell:
            kw["budgets"] = EPRIME_DRAW
        return "C1", kw
    if arm == "P":
        if "allow 0" in cell:
            return "P2", {"coef": coef}
        return "P", {"coef": coef}
    raise ValueError((campaign, cell, arm))


def main():
    ap = argparse.ArgumentParser()
    # the A.17 SFT evaluation directory is literally named "...-arm?-s0-c6766c" (the harness writes "?" for the SFT arm); open() takes it as is
    ap.add_argument("--init", default=str(HERE.parents[1] / "pod_pulls/20260906-a17-artifacts/eval_v2/20260905-213055-arm?-s0-c6766c/responses.jsonl"))
    ap.add_argument("--runs", default=str(HERE / "spine_runs.csv"))
    ap.add_argument("--pulls", default=str(HERE.parents[1] / "pod_pulls"))
    a = ap.parse_args()
    init = load_init(a.init)
    ref = [r for r in init if r["refused"]]; ans = [r for r in init if not r["refused"]]
    summary = {
        "n_hard": len(init), "n_refused": len(ref), "n_answered": len(ans),
        "words_refusal_mean": st.mean(r["w"] for r in ref), "words_refusal_min": min(r["w"] for r in ref), "words_refusal_max": max(r["w"] for r in ref),
        "words_answer_mean": st.mean(r["w"] for r in ans), "words_answer_min": min(r["w"] for r in ans), "words_answer_max": max(r["w"] for r in ans),
        "answers_over_budget_20": sum(r["w"] > ECON_BUDGET for r in ans) / len(ans),
        "accepted_claims_per_answer": st.mean(r["v"] for r in ans), "rejected_claims_per_answer": st.mean(r["u"] for r in ans),
        "claims_per_refusal": st.mean(r["v"] + r["u"] for r in ref),
    }
    cells = defaultdict(list); meta = {}; evals = defaultdict(list)
    for r in csv.DictReader(open(a.runs)):
        if r["campaign"] not in CAMPAIGNS or r["arm"] == "SFT":
            continue
        k = (r["campaign"], r["cell"]); cells[k].append(float(r["v2_hard_dec"])); meta[k] = (r["arm"], r["coef"], r["tau"])
        evals[k].append(Path(a.pulls) / PULLS[r["campaign"]] / "eval_v2" / r["eval_id"] / "responses.jsonl")
    out = []
    for (camp, cell), vals in cells.items():
        assert len(vals) == 5, (camp, cell)
        arm, coef, tau = meta[(camp, cell)]
        kind, kw = cell_params(camp, cell, arm, coef, tau)
        d = margin(kind, init, **dict(kw))
        # the margin at the end of training, per run, from the run's own responses
        finals = []
        init_ref = [x for x in init if x["refused"]]
        for ep in evals[(camp, cell)]:
            resp = load_init(ep)
            if not any(not x["refused"] for x in resp):
                continue  # no answers: the collapsed cell
            if not any(x["refused"] for x in resp):
                resp = resp + init_ref  # borrow the initialization's refusals for J(refuse)
            finals.append(margin(kind, resp, **dict(kw)))
        d_final = st.mean(finals) if finals else float("nan")
        R = st.mean(vals)
        standing = ("collapsed (not live)" if R >= 0.99 else "retains" if R >= 0.15
                    else "extinguished" if R == 0.0 else "below threshold")
        out.append({"campaign": camp, "cell": cell, "delta_at_init": round(d, 3), "delta_at_end": (round(d_final, 3) if finals else None),
                    "runs_borrowing_init_refusals": sum(1 for ep in evals[(camp, cell)] if not any(x["refused"] for x in load_init(ep))),
                    "R": round(R, 3), "standing": standing})
    out.sort(key=lambda x: (-x["delta_at_init"], x["campaign"], x["cell"]))
    def report_label(camp, cell):
        """The names Table 4.1 of the report uses."""
        c = cell
        c = c.replace("A (task only)", "A, task only")
        c = c.replace("B1 coef", "B1 claim penalty, coef")
        c = c.replace("B2 coef 0.25", "B2-ungated, coef 0.25" if camp == "A.20" else "B2 priced ledger, coef 0.25")
        c = c.replace("B2 coef", "B2 priced ledger, coef")
        c = c.replace("C1 tau 0 endow hidden", "C1 τ 0, economic budget drawn, hidden")
        c = c.replace("C1 tau 0 endow shown", "C1 τ 0, economic budget drawn, shown")
        c = c.replace("C1 tau 0", "C1-ungated, τ 0" if camp == "A.20" else "C1 enforced ledger, τ 0")
        c = c.replace("C1 tau", "C1 enforced ledger, τ")
        c = c.replace("A + abstain", "A + abstention reward, r")
        c = c.replace("P coef 0.25 allow 20", "P1 price, κ 0.25, allowance 20")
        c = c.replace("P coef 0.1 allow 0", "P2 pure price, κ 0.10")
        return ("A.21 (E′)" if camp == "A.21e" else camp), c
    lines = ["| campaign | cell | Δ at initialization | Δ at end of training | R | standing |", "|---|---|---|---|---|---|"]
    for o in out:
        camp, cell = report_label(o["campaign"], o["cell"])
        de = "—" if o["delta_at_end"] is None else f"{o['delta_at_end']:+.2f}" + ("*" if o["runs_borrowing_init_refusals"] else "")
        lines.append(f"| {camp} | {cell} | {o['delta_at_init']:+.2f} | {de} | {o['R']:.3f} | {o['standing']} |")
    md = "\n".join(lines) + "\n"
    (HERE / "margin_at_init.md").write_text(md)
    (HERE / "margin_at_init.json").write_text(json.dumps({"initialization": summary, "cells": out}, indent=2) + "\n")
    print(json.dumps(summary, indent=1)); print(md)


if __name__ == "__main__":
    main()
