# HaluGuard: hallucination detection with selective abstention

An LLM wrapper that answers only when it is confident enough, with a **statistical guarantee** on the
error rate of the answers it does give.

```
question → LLM (1 greedy + 5 sampled answers)
        → uncertainty features: token entropy, semantic entropy (NLI clustering), answer agreement
        → logistic-regression meta-classifier → calibrated P(correct)
        → threshold certified by Clopper-Pearson risk control → answer or abstain
```

## Run it
```
pip install -r requirements.txt
python -m pytest tests -q
python run_pipeline.py --n 1000 --out features.jsonl     # GPU recommended (or use HaluGuard_Colab.ipynb)
python evaluate.py --features features.jsonl             # tables + risk_coverage.png
python make_demo.py --features features.jsonl            # open demo.html
```
`demo_sample.html` was built from synthetic data only. Regenerate it from real results before presenting.

## Results (fill in from your run)
| Signal | AUROC | AURC |
|---|---|---|
| Token entropy | | |
| Semantic entropy | | |
| Answer agreement | | |
| Combined + calibrated | | |

Base accuracy: __  ·  ECE: __  ·  Coverage at α=10%: __ (test risk __)

## Design decisions (interview talking points)
- **Black-box friendly.** Everything except token entropy needs only text outputs.
- **Semantic entropy** clusters answers by bidirectional NLI entailment, so paraphrases don't inflate uncertainty.
- **Why not plain split conformal?** It gives marginal coverage, not a bound on error *among accepted answers*.
  Selective prediction needs risk control: a Clopper-Pearson upper bound on accepted-answer error over a
  fixed threshold grid, Bonferroni-corrected. Guarantee: with prob ≥ 1-δ, accepted error ≤ α (i.i.d. data).
- **Three-way split**: train meta-classifier / calibrate threshold / report on held-out test. No leakage.
- Unit test checks the guarantee empirically: violations across 200 simulated trials stay near δ.

## Limitations (say these before they ask)
- Labels are alias-containment matching on TriviaQA, which can mislabel correct paraphrases.
- Short-answer factoid QA only. Long-form generation needs claim-level checks (FActScore-style).
- The guarantee assumes calibration and test data come from the same distribution; it breaks under shift.
- Discrete semantic entropy with K=5 is a coarse estimate; larger K is better but costs more.
- Small test sets make the realised risk noisy around α.

## Extensions
Hidden-state probes, token-level highlighting in the demo, R-Tuning / abstention-aware fine-tuning,
RAG faithfulness (RAGTruth), false-premise sets, OOD evaluation.
