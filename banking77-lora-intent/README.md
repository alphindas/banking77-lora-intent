# Banking Intent Classification: LoRA Fine-Tuning vs. Zero-Shot vs. a Classic Baseline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alphindas/banking77-lora-intent/blob/main/banking77_lora_finetune.ipynb)

A bank gets thousands of customer messages a day ("my card still hasn't arrived", "why was I charged a fee?"). Each one has to go to the right team or flow. This project teaches a small open LLM, **Qwen2.5-0.5B-Instruct**, to sort those messages into **77 intents** using **LoRA** fine-tuning. It then measures whether the fine-tuned model is actually worth it, compared with two cheaper options.

Everything runs in one Colab notebook on a free T4 GPU.

## Results

Full official Banking77 test set (3,079 messages after removing duplicates), one run, seed 42.

| Model | Accuracy (95% CI) | Macro-F1 | Invalid answers | Latency / message |
|---|---|---|---|---|
| TF-IDF + logistic regression (CPU) | 89.1% (88.0–90.2%) | 0.890 | 0.0% | 0.1 ms |
| Qwen2.5-0.5B, zero-shot | 19.3% (17.9–20.7%) | 0.187 | 19.8% | 44.5 ms |
| **Qwen2.5-0.5B + LoRA** | **93.0% (92.2–93.9%)** | **0.932** | **0.3%** | **24.4 ms** |

![Accuracy chart](results/accuracy.png)

**What the numbers say:**
- **LoRA vs. zero-shot:** +73.8 points (95% CI 72.1 to 75.4). Fine-tuning fixed 2,277 messages the zero-shot model got wrong, and broke 6. McNemar p < 1e-300.
- **LoRA vs. TF-IDF + logistic regression:** +4.0 points (95% CI 2.9 to 5.0). The fine-tuned model alone was right on 202 messages, the classic model alone on 79. McNemar p ≈ 1.4e-13. The gain is real but modest: the simple model is a strong rival on this dataset.
- **Cheaper prompts:** the prompt shrinks from 424 tokens to 48 per request, because the fine-tuned model no longer needs the full list of 77 intents.
- **Training cost:** 9.6 minutes on a free Colab T4, with 1.7% of the model's weights trained.

**Where it still struggles** (see `results/per_class_metrics.csv`): intents that mean almost the same thing. The most common mix-ups are `card_arrival` vs. `card_delivery_estimate`, `balance_not_updated_after_bank_transfer` vs. `transfer_timing`, and `card_payment_not_recognised` vs. `direct_debit_payment_not_recognised`. Several of these are borderline even for a human reader.

**When to pick which:** if 89% is good enough, the TF-IDF model is far cheaper (CPU only, under a millisecond). The LoRA model earns its GPU cost when the extra 4 points matter, for example when a wrong route means a customer gets sent to the wrong team.

## Why there are two baselines

- **Zero-shot LLM:** shows what the model can do with no training, given only the list of intents.
- **TF-IDF + logistic regression:** a simple, old-school text classifier that trains in under a minute on a CPU. If a fine-tuned LLM can't clearly beat this, it isn't worth the extra GPU cost. Banking77 is a clean, single-intent dataset, so the classic model is a strong rival here, and the notebook tests the gap for significance instead of assuming it.

## How it works

```
Banking77 (PolyAI)  ->  clean + de-duplicate + leakage check  ->  train / val / test
        |
        +-> TF-IDF + logistic regression  --------------------------+
        +-> Qwen2.5-0.5B zero-shot (all 77 intents in the prompt) --+--> same test set
        +-> Qwen2.5-0.5B + LoRA (loss on answer tokens only) -------+    accuracy, macro-F1, CI,
                                                                         McNemar, latency, errors
                                  -> save adapter + model card -> reload from disk -> check answers match
```

**Training setup:** LoRA r=16, alpha=32, dropout 0.05 on all attention and MLP layers (about 1.7% of the weights trainable). Learning rate 2e-4, cosine schedule, 2 epochs, early stopping on validation loss. Takes about 10 minutes on a T4.

**Evaluation choices:**
- **Strict parsing:** any answer that isn't one of the 77 labels counts as wrong ("INVALID").
- **Leakage guard:** 6 training messages that also appear in the test set are removed.
- **Confidence intervals:** paired bootstrap, 2,000 resamples.
- **Significance:** McNemar's exact test on the same messages.
- **Reload check:** the saved adapter is loaded back from disk and must give the same answers as the in-memory model.

## A bug the evaluation caught

The first version of this notebook scored two intents at 0% every time: `Refund_not_showing_up` and `reverted_card_payment?`. Banking77 spells these two labels with a capital letter and a `?`. The answer cleaner lowercased the model's reply and removed punctuation, then compared it to the *raw* label list. So even a perfect answer could never match. That hid about 2.6% of the test set.

The fix maps each cleaned label back to its original spelling, and the notebook now checks that all 77 labels survive the round trip before any scoring happens. After the fix, the invalid-answer rate of the fine-tuned model fell from 2.7% (earlier 1,000-message run) to 0.3% (full test set).

## Run it yourself

1. Click the **Open in Colab** badge.
2. `Runtime -> Change runtime type -> T4 GPU`
3. `Runtime -> Run all` (about 30–45 minutes for the full test set)

For a quicker run, set `eval_test_samples = 1000` in the config cell.

## Repository layout

```
banking77_lora_finetune.ipynb   the full pipeline, with outputs
results/
  results.json                  every metric, config and environment detail
  per_class_metrics.csv         precision / recall / F1 for each of the 77 intents
  predictions.csv               every test message with all three models' answers
  labels.json                   the 77 intent labels
  accuracy.png                  the chart above
requirements.txt                for running outside Colab
```

The LoRA adapter (about 45 MB) is not stored in this repo. Run the notebook to recreate it.

## Limitations

- English only, single-intent messages (Banking77 has no messages with two intents).
- One training run with one seed, so there's no measure of how much results vary between runs.
- Strict parsing counts near-miss answers as wrong. That's harsh, but it matches how a router would use the label.
- A 0.5B model was chosen to fit a free GPU. Larger models would likely score higher.

## Data

[Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI (CC BY 4.0). Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, 2020.
