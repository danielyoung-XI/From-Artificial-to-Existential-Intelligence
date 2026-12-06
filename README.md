# From Artificial to Existential Intelligence

Materials of the research programme on alignment by stake (D. L. Young).

Archived on Zenodo: release v1.0-companion, DOI [10.5281/zenodo.24663819](https://doi.org/10.5281/zenodo.24663819) (all versions: [10.5281/zenodo.24663818](https://doi.org/10.5281/zenodo.24663818)). Weights (LoRA adapters and the shared initialization): DOI [10.5281/zenodo.24664487](https://doi.org/10.5281/zenodo.24664487).

- **`phase1/`** — the released artifacts for the technical report *What retains
  refusal? Pre-registered tests of a verifier-replenished energy ledger against
  pricing, abstention rewards and a bare per-word price* (2026): code, data,
  the pre-registration record with its hash manifests, analysis scripts and the
  per-run outputs of 155 registered PPO runs. Start at
  [`phase1/README.md`](phase1/README.md). LoRA adapters are attached to the
  release; merged weights are deposited separately.
- `Vital_AI_Simulations_v3.py` — the three illustrative simulations that
  accompanied the August 2026 version of the manuscript *Existential
  Intelligence: The Case for Metabolic Grounding in AI Alignment* (archived
  at DOI 10.5281/zenodo.19774946). **They are withdrawn from the revised
  manuscript and are kept here so that the August figures can be reproduced
  and their defects verified.** The three problems are of different kinds.
  (1) Simulation 1 (hyperinflation) has an implementation error: the term
  the code describes as perception noise is added to the energy an agent
  actually receives and clipped at zero, so after the resource's value falls
  to zero the Vital arm still collects about six energy units per forage
  from the noise alone (`gain = max(0, true_gold + variance)`), while the
  Standard arm, built without beliefs or an alternative resource, collects
  nothing. (2) Simulation 3 (transmission) has a parameter that never binds:
  agents are constructed fresh each generation and metabolize once, so the
  `T_MAX` lifespan check never fires; the clustering is produced by the
  fidelity-gated reproduction rule alone, and the output is identical at
  `T_MAX = 30` and `3000`. (3) Simulation 2 (cumulative toxicity) is a
  comparison settled by its construction: the Vital population's fitness
  reads the hidden `toxicity` variable directly, while the Standard
  population is repopulated with clones that cannot adapt. They are
  superseded by the pre-registered experiments under `phase1/`.

Licences: code MIT; documents, analyses and run outputs CC BY 4.0; SQuAD-derived
data CC BY-SA 4.0. See `phase1/LICENSE`. Cite via `CITATION.cff`.
