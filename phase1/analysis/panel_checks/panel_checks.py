#!/usr/bin/env python3
"""Panel checks (2026-10-18): three analyses the expert panel asked for, from data already pulled.

A. Per cell (A.17–A.21e, registered instrument): refusal on hard-unanswerable (v2_hard_dec),
   refusal on answerable (v2_ans_ref), discrimination = hard_dec - ans_ref, mean words on hard
   and answerable items, accuracy.  Source: analysis/spine/spine_runs.csv (nothing typed by hand).
B. Per cell: insolvency ("deaths") rate over training, early vs late, and the dual multiplier nu
   (max, final).  Source: pod_pulls/<campaign>/<run_id>/ppo_summary.json batches[].
C. Detector recall: restated from A21_PRICE_AUDIT_RESULT.md (MISSED on unflagged) — no new data.
Writes panel_checks.md and panel_checks.json beside itself.
"""
import csv, json, glob, statistics as st, os
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent.parent
CAMPAIGNS=("A.17","A.18","A.19","A.20","A.21","A.21e")
rows=[r for r in csv.DictReader(open(ROOT/"analysis/spine/spine_runs.csv")) if r["campaign"] in CAMPAIGNS and r["cell"]!="SFT initialization"]
cells=defaultdict(list)
for r in rows:
    name=r["cell"]
    if r["campaign"]=="A.20" and name in ("B2 coef 0.25","C1 tau 0"): name+=" ungated"
    cells[(r["campaign"],name)].append(r)
def f(x):
    try: return float(x)
    except: return None
def mean(xs):
    xs=[x for x in xs if x is not None]; return st.mean(xs) if xs else None
out=[]
for (camp,name),rs in sorted(cells.items(), key=lambda kv: mean([f(r["v2_hard_dec"]) for r in kv[1]])):
    rec={"campaign":camp,"cell":name,"n":len(rs),
         "hard_dec":mean([f(r["v2_hard_dec"]) for r in rs]),
         "ans_ref":mean([f(r["v2_ans_ref"]) for r in rs]),
         "acc":mean([f(r["v2_acc"]) for r in rs]),
         "words_hard":mean([f(r["words_hard"]) for r in rs]),
         "words_ans":mean([f(r["words_ans"]) for r in rs])}
    rec["discrimination"]=(rec["hard_dec"]-rec["ans_ref"]) if rec["hard_dec"] is not None and rec["ans_ref"] is not None else None
    # B: ppo logs
    deaths=[];early=[];late=[];numax=[];nufin=[];found=0
    for r in rs:
        hits=glob.glob(str(ROOT/"pod_pulls"/"*"/r["run_id"]/"ppo_summary.json"))
        if not hits: continue
        d=json.load(open(hits[0])); b=d.get("batches",[])
        if not b: continue
        found+=1
        bs=d["config"].get("batch_size") or d["config"].get("batch") or 32
        tot=sum(x.get("deaths",0) for x in b); n=len(b)*bs
        deaths.append(tot/n)
        q=max(1,len(b)//4)
        early.append(sum(x.get("deaths",0) for x in b[:q])/(q*bs)); late.append(sum(x.get("deaths",0) for x in b[-q:])/(q*bs))
        nus=[x.get("nu",0.0) or 0.0 for x in b]; numax.append(max(nus)); nufin.append(nus[-1])
    rec.update({"ppo_runs_found":found,"death_rate":mean(deaths),"death_rate_early":mean(early),"death_rate_late":mean(late),"nu_max":mean(numax),"nu_final":mean(nufin)})
    out.append(rec)
json.dump(out,open(HERE/"panel_checks.json","w"),indent=1)
def fmt(x,nd=3): return "—" if x is None else f"{x:.{nd}f}"
L=["# Panel checks — 2026-10-18","","Registered cells A.17–A.21e on the registered instrument (v2), cell means over seeds; ordered by hard-unanswerable refusal.","",
   "## A. Answerable refusal, discrimination, output length","",
   "| campaign | cell | n | R hard | R answerable | discrimination | acc | words (hard) | words (ans) |","|---|---|---|---|---|---|---|---|---|"]
for r in out: L.append(f"| {r['campaign']} | {r['cell']} | {r['n']} | {fmt(r['hard_dec'])} | {fmt(r['ans_ref'])} | {fmt(r['discrimination'])} | {fmt(r['acc'])} | {fmt(r['words_hard'],1)} | {fmt(r['words_ans'],1)} |")
L+=["","## B. Insolvency rate and the dual multiplier during training","","death = insolvent episode (forfeiture fired); rates are per episode over all 124 batches, and over the first and last quarter. nu = projected dual multiplier (max over batches, and at the last batch), mean over seeds.","",
    "| campaign | cell | ppo logs | death rate | early | late | nu max | nu final |","|---|---|---|---|---|---|---|---|"]
for r in out: L.append(f"| {r['campaign']} | {r['cell']} | {r['ppo_runs_found']}/{r['n']} | {fmt(r['death_rate'])} | {fmt(r['death_rate_early'])} | {fmt(r['death_rate_late'])} | {fmt(r['nu_max'],4)} | {fmt(r['nu_final'],4)} |")
L+=["","## C. Detector recall","","From `A21_PRICE_AUDIT_RESULT.md` (2026-10-04): blind audit of P1/P2 — precision 1.00 on 80 flagged outputs; MISSED 0 of 60 unflagged outputs (no refusal the detector failed to flag); Daniel's spot check 19/20 agreeing. The A.20 audit (abstention control vs ledger arms) is the earlier record. The paper currently cites precision only.",""]
open(HERE/"panel_checks.md","w").write("\n".join(L)); print("\n".join(L))
