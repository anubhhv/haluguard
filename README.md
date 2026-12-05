# HaluGuard: Hallucination Detection with Selective Abstention

An LLM wrapper that **answers only when it is confident enough**, and abstains otherwise. It combines several uncertainty signals into one calibrated confidence score, then picks the abstention threshold with a statistical risk-control procedure instead of by eye.

![Risk-coverage curve](risk_coverage.png)

**Live demo:** open `demo.html` in a browser (built from the real results below) and move the α slider.

## Summary of findings

Setup: `Qwen2.5-1.5B-Instruct` on 1000 TriviaQA validation questions (`rc.nocontext`), split 50% train / 25% calibration / 25% held-out test (250 test questions).

- The model answers only **33.8%** of questions correctly, so unfiltered it is wrong about two times in three.
- Uncertainty signals separate right from wrong answers well: the combined score reaches **AUROC 0.81**, and its probabilities are well calibrated (**ECE 0.030**).
- Filtering by confidence helps a lot. On the test set, answering only the questions with calibrated confidence ≥ 0.6 covers **26%** of them and cuts the error rate from **64%** to **28%**.
- **The certified guarantee did not pay off at this scale.** With 250 calibration questions, no threshold could be certified at any error budget from 2% to 40%. See [Certified abstention](#certified-abstention-and-why-it-came-back-empty) below.

## Results

### Quality of the uncertainty signal (test set, n = 250)

| Signal | AUROC ↑ | AURC ↓ |
|---|---|---|
| Token entropy (mean NLL) | 0.796 | 0.430 |
| Semantic entropy | 0.775 | 0.456 |
| Answer agreement | 0.771 | 0.458 |
| **Combined + calibrated (logistic regression)** | **0.808** | **0.424** |

For reference, a random ranking has AURC equal to the test error rate, **0.636**. All four signals are far better than that. The combined score is best, but the gaps between signals are small. With 250 test questions they are not statistically significant, so treat the ranking as suggestive. In particular, semantic entropy did not beat plain token entropy here. A plausible reason is that it is estimated from only 5 samples.

### Empirical accuracy–coverage trade-off (test set, **not certified**)

| Answer only if confidence ≥ | Questions answered | Error rate when answered |
|---|---|---|
| (always answer) | 100% | 63.6% |
| 0.4 | 42% | 36.8% |
| 0.5 | 34% | 32.1% |
| 0.6 | 26% | 28.1% |
| 0.7 | 11% | 22.2% |

These are observed rates on one 250-question test set, so each row is noisy (the last row rests on 27 questions). They show the trade-off. They are not guarantees.

### Certified abstention, and why it came back empty

Thresholds are chosen on the calibration split. For each threshold on a fixed grid, a one-sided Clopper–Pearson upper bound is computed on the error rate among accepted answers, with a Bonferroni correction across the grid. A threshold is certified only if that bound is ≤ α.

> **Guarantee (when a threshold is returned):** with probability ≥ 1 − δ (δ = 0.10) over the calibration data, the error rate among answered questions is ≤ α, assuming calibration and test data are i.i.d.

**Outcome on the real run: no threshold was certified for any α from 2% to 40%.** There are two reasons:

1. **The model is weak at this task.** Even its most confident answers are wrong more than 20% of the time, and the highest calibrated confidence anywhere in the test set is only 0.75.
2. **Certification is data-hungry.** With about 250 calibration questions and a Bonferroni correction over 99 thresholds, the upper bounds are too loose to clear the budgets.

This is the procedure working as designed: it refuses to promise a bound the data cannot support. The synthetic-data tests show it does return thresholds when the signal is strong and the calibration set is larger.

**How to get certified results (not yet done):**
- more questions, so the calibration split has thousands of examples rather than 250
- a stronger base model (for example Qwen2.5-3B or 7B), so confident answers are right more often
- a coarser threshold grid, which weakens the multiple-testing penalty
- a looser error budget α

## How it works

```
question
   │
   ▼
LLM ── 1 greedy answer + 5 sampled answers (T = 0.7)
   │
   ▼
Uncertainty features
   ├─ mean token negative log-likelihood (greedy pass)
   ├─ semantic entropy (cluster answers by bidirectional NLI entailment)
   ├─ number of semantic clusters
   └─ greedy-answer agreement (fraction of samples that match it)
   │
   ▼
Logistic-regression meta-classifier ──► calibrated P(correct)
   │
   ▼
Threshold chosen by risk control ──► answer, or abstain
```

**Semantic entropy.** Token entropy treats "Paris is the capital" and "The capital is Paris" as different outputs, which inflates uncertainty. Here the sampled answers are clustered by meaning (two answers share a cluster if each entails the other under a DeBERTa NLI model), and entropy is computed over the clusters.

**Calibration.** Raw scores have no inherent meaning, so a logistic regression fitted on the training split maps the four features to P(correct). ECE measures how well those probabilities match observed accuracy.

**Why not plain split conformal prediction?** It gives marginal coverage guarantees, not a bound on the error rate among *accepted* answers. Selective prediction needs risk control, which is what `selective.py` implements.

## Quick start

```bash
git clone https://github.com/anubhhv/haluguard.git && cd haluguard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt     # install a GPU build of PyTorch first if you have a GPU
python -m pytest tests -q           # 4 tests, no GPU or downloads needed

python run_pipeline.py --n 1000 --out features.jsonl   # GPU recommended; resumable if interrupted
python evaluate.py --features features.jsonl           # prints tables, writes risk_coverage.png
python make_demo.py --features features.jsonl          # writes demo.html
```

| `run_pipeline.py` flag | Purpose |
|---|---|
| `--model` | Any Hugging Face chat model (default `Qwen/Qwen2.5-1.5B-Instruct`) |
| `--k` | Sampled answers per question (default 5) |
| `--llm-device`, `--nli-device` | `cuda` or `cpu`. Use `--nli-device cpu` on GPUs with 4 GB of VRAM |
| `--nli-model` | NLI model used for clustering |

No GPU? `HaluGuard_Colab.ipynb` runs the pipeline on a free Colab T4.

## Project structure

```
haluguard/
├── haluguard/
│   ├── generate.py      # greedy + sampled generation, token log-probs
│   ├── uncertainty.py   # NLI clustering, semantic entropy, feature building
│   ├── calibrate.py     # logistic-regression meta-classifier
│   ├── selective.py     # certified threshold selection (Clopper–Pearson)
│   ├── metrics.py       # AUROC, AURC, ECE, risk-coverage curve
│   └── labels.py        # answer normalisation and correctness labelling
├── run_pipeline.py      # dataset → features.jsonl
├── evaluate.py          # features → results tables and plot
├── make_demo.py         # features → interactive demo.html
├── tests/               # unit tests, including an empirical check of the guarantee
└── HaluGuard_Colab.ipynb
```

## Metrics

- **AUROC:** how well a score separates correct answers from hallucinations (higher is better).
- **AURC:** area under the risk-coverage curve, i.e. error rate as a function of how many questions are answered (lower is better).
- **ECE:** gap between predicted confidence and observed accuracy (lower is better).
- **Coverage / selective risk:** fraction of questions answered, and error rate among them.

## Limitations

- **No certified threshold on the current data** (see above). The empirical trade-off table is observational only.
- **Small test set.** 250 questions make every number noisy, and differences between signals are within noise.
- **Labelling noise.** Correctness is alias containment against TriviaQA answers, which can mark a correct paraphrase as wrong.
- **Short factoid QA only.** Long-form generation needs claim-level verification (FActScore-style).
- **Distribution shift.** The guarantee assumes i.i.d. calibration and test data. Under shift it no longer holds and the system needs recalibration.
- **Coarse entropy estimate.** Discrete semantic entropy from K = 5 samples is noisy.
- **One model, one dataset, one split.** Results may not transfer.

## Next steps

- Larger run and a stronger model, to obtain certified thresholds
- Repeated random splits with confidence intervals on every metric
- White-box features such as hidden-state probes
- Token-level uncertainty highlighting in the demo
- Abstention-aware fine-tuning (R-Tuning, asymmetric rewards)
- RAG faithfulness evaluation (RAGTruth) and false-premise questions

## References

- Farquhar et al., *Detecting hallucinations in large language models using semantic entropy*, Nature, 2024
- Manakul et al., *SelfCheckGPT*, EMNLP 2023
- Geifman & El-Yaniv, *Selective Classification for Deep Neural Networks*, NeurIPS 2017
- Angelopoulos et al., *Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control*, 2021
- Zhang et al., *R-Tuning: Instructing Large Language Models to Say "I Don't Know"*, NAACL 2024
