# ADR 0002: Synthetic dataset generator over MovieLens

Status: accepted

## Context

The cold-start ablation is the core claim of this repo. It requires a
dataset where the cold-user fraction is controllable and the collaborative
structure is known to exist. Candidates: MovieLens (the standard) or a
purpose-built synthetic generator.

## Decision

Build a deterministic synthetic generator (Dirichlet taste vectors, Zipf
popularity with a tempered exponent, lognormal activity, and a configured
cold segment).

## Rationale

- Reproducibility: one seed regenerates the exact dataset in CI on every
  run, with no download step, license text, or hosting question.
- Controllability: cold_user_fraction is a config value, so the ablation
  can be rerun at 5%, 15%, or 40% cold users to test sensitivity.
- Honesty about difficulty: the generator initially produced a
  popularity-dominated dataset where no model could beat the popularity
  baseline. Diagnosing and fixing that (see the war story in the README)
  demonstrated more about recommender behavior than a canned dataset
  would have.

## Consequences

- Absolute metric values are not comparable to published MovieLens
  results and are only meaningful relative to each other within this
  repo. The README states this explicitly.
- Swapping in a real dataset is a data-loading change only; the pipeline
  contract (user_id, item_id, ts) is dataset-agnostic.
