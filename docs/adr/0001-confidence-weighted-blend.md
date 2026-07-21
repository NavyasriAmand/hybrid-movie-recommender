# ADR 0001: Confidence-weighted score blending over a learned meta-model

Status: accepted

## Context

The hybrid must combine three signals: BPR matrix factorization, item kNN,
and a popularity prior. Two candidate designs:

1. A learned meta-model (stacking): train a small ranker on component
   scores plus user features.
2. A closed-form blend with a per-user weight alpha(u) = n_u / (n_u + tau),
   where n_u is the user's training interaction count.

## Decision

Use the closed-form confidence-weighted blend (option 2).

## Rationale

- A meta-model needs a second holdout to avoid leaking the evaluation
  split into blend training. On a catalog of this size the extra split
  starves cold users of data, which is exactly the segment this project
  targets.
- The closed-form blend is interpretable in one sentence: trust
  personalization in proportion to evidence. That property matters when
  explaining ranking changes to product stakeholders.
- It degrades smoothly. There is no hard cold/warm cliff, so a user's
  ranking quality never jumps discontinuously as they cross a threshold.
- Measured result: the blend beats every individual component in every
  segment (see the ablation table in the README), so the added complexity
  of stacking is not currently paying for anything.

## Consequences

- tau is a hyperparameter that must be tuned per catalog. It is exposed
  in config, not hardcoded.
- If future features (context, session signals) are added, revisit
  stacking; the closed form cannot exploit feature interactions.
