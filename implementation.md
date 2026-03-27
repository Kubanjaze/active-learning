# Phase 44 — Active Learning Loop (Uncertainty Sampling)

**Version:** 1.1 | **Tier:** Standard | **Date:** 2026-03-26

## Goal
Simulate an active learning loop using uncertainty sampling with RF.
Start with a small labeled set, iteratively select the most uncertain compounds to label next.
Track cumulative actives found vs random selection baseline.

CLI: `python main.py --input data/compounds.csv --initial 5 --iterations 10`

Outputs: al_results.csv, al_curve.png

## Logic
- Initial labeled set: 5 random compounds (seed=42)
- Pool: remaining 40 compounds
- Each iteration: train RF on labeled set, predict on pool
- Uncertainty = |predict_proba - 0.5| → select compound closest to 0.5 (most uncertain)
- Add selected compound to labeled set, remove from pool
- Track: cumulative actives found after each labeling step
- Compare vs random selection (expected active rate = hit_rate)

## Key Concepts
- Uncertainty sampling active learning — select compound closest to decision boundary (|p - 0.5|)
- Pool-based active learning loop with iterative RF retraining
- Cumulative actives discovered vs random selection baseline
- scikit-learn `RandomForestClassifier` with ECFP4 fingerprints

## Verification Checklist
- [x] Initial set of 5 compounds selected with seed=42
- [x] 15 iterations completed (5 initial + 10 selected)
- [x] AL finds 13 actives vs 13.3 expected random (negligible advantage)
- [x] al_results.csv and al_curve.png saved to output/

## Risks
- 66.7% hit rate makes random selection nearly as effective as any intelligent strategy
- All-active initial set prevents the model from learning the active/inactive boundary early

## Actual Results (v1.1)

- **Initial 5 compounds:** 5/5 actives (lucky draw from 66.7% hit rate)
- **After 15 iterations:** 13 actives found (uncertainty sampling)
- **Random baseline:** 13.3 actives expected
- **AL advantage:** −0.3 (negligible)

**Key insight:** With 30/45 = 66.7% hit rate and an all-active initial set, uncertainty sampling degenerates to near-random (no inactives to learn boundary from). The dataset is too small and too activity-biased for active learning to shine. AL is most effective on imbalanced datasets (few actives in a large pool).
