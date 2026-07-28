---
base_model: unsloth/Qwen3.5-4B
library_name: peft
license: cc-by-sa-4.0
language:
- tr
- en
datasets:
- Erenyanic/seasoned-advice-dataset
tags:
- lora
- peft
- unsloth
- qwen3.5
- sft
- cooking
- reasoning
- turkish
---

# Qwen3.5-4B - Seasoned Advice LoRA

LoRA adapter for `unsloth/Qwen3.5-4B`, fine-tuned on the
[Seasoned Advice dataset](https://huggingface.co/datasets/Erenyanic/seasoned-advice-dataset):
500 bilingual (Turkish / English) cooking and food-science conversations from
[Seasoned Advice](https://cooking.stackexchange.com), each assistant turn carrying a reasoning trace.

Trained on both language splits (1,000 examples), language layers only, r=32, 2 epochs.
The model answers with a `<think>` reasoning block followed by the answer, in Turkish or English.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| [`Seasoned_Advice_LoRA_Finetune.ipynb`](Seasoned_Advice_LoRA_Finetune.ipynb) | Fine-tunes this adapter with Unsloth on the Seasoned Advice dataset. |
| [`MMLU_Benchmark_Colab.ipynb`](MMLU_Benchmark_Colab.ipynb) | General-knowledge benchmark (Turkish MMLU, 6,200 questions) — base vs. fine-tuned. |
| [`Seasoned_Advice_Benchmark_Colab.ipynb`](Seasoned_Advice_Benchmark_Colab.ipynb) | Domain benchmark on a held-out slice of the model's own fine-tuning data — base vs. fine-tuned. |
| [`Multi_Model_Benchmark_Colab.ipynb`](Multi_Model_Benchmark_Colab.ipynb) | The same held-out benchmark widened to seven models across six families, judged as a full round robin. |
| [`Qwen3_5_(4B)_Vision.ipynb`](Qwen3_5_(4B)_Vision.ipynb) | Unsloth's official Qwen3.5 (4B) Vision example notebook, kept for reference — the fine-tuning notebook above was adapted from it. Not this project's own work. |

## Limitations

Narrow domain, 1,000 examples. Source answers are community-written and not fact-checked -
do not rely on this model for food-safety decisions.

## Licence

CC BY-SA 4.0, inherited from the Stack Exchange source content.

## 📊 Turkish MMLU Benchmark Results

Evaluated on the [alibayram Turkish MMLU](https://huggingface.co/datasets/alibayram/yapay_zeka_turkce_mmlu_model_cevaplari) benchmark over **the full dataset (6200 questions across 62 sections)**. Scoring reuses the official [`olcum.py`](https://huggingface.co/datasets/alibayram/yapay_zeka_turkce_mmlu_bolum_sonuclari/blob/main/olcum.py) prompt and `cevap_dogru_mu` function verbatim; inference was run with `transformers`/`unsloth` (4-bit, greedy decoding, thinking disabled).

### Base vs. Fine-tuned

| Model | Correct | Accuracy |
|---|---|---|
| Base — `unsloth/Qwen3.5-4B` | 4168/6200 | **67.23%** |
| Fine-tuned — `qwen3.5-4b-seasoned-advice-lora` | 4173/6200 | **67.31%** |
| **Difference** | | **+0.08** |

On the same benchmark, my fine-tuned model ranks **#21 of 68** and the base model ranks **#22 of 68** among all listed models.

### Interpretation

The fine-tuned model performs on par with its base (67.31% vs. 67.23%, a +0.08 pt gap — 5 of 6200 questions, within run-to-run noise). This is the expected outcome: the LoRA adapter was trained on the bilingual (Turkish and English) *seasoned-advice* conversational dataset, a domain unrelated to Turkish MMLU's academic and professional knowledge. The meaningful result is that domain specialization did **not** degrade the model's general knowledge — there is no catastrophic forgetting, and a few professional-services sections (e.g. Business Management, Emergency & Disaster Management, HR) even improved by a few points. For an advice-tuned model, a general-knowledge benchmark like this serves as a **regression check** rather than a target metric.

<details><summary><b>Full leaderboard ranking — my two models (⭐) inserted into the official 68-model table</b></summary>

> ℹ️ Reference rows are from the official [leaderboard](https://huggingface.co/datasets/alibayram/yapay_zeka_turkce_mmlu_liderlik_tablosu) (run via Ollama, Q4_K_M). My two ⭐ rows were run via `transformers` (4-bit); the runtimes differ slightly, so read cross-pipeline comparisons as indicative rather than exact.

| Rank | Model | Size | Accuracy |
|---|---|---|---|
| 1 | gpt-4o | Unknown | 84.84 |
| 2 | claude-3-5-sonnet-20240620 | Unknown | 84.4 |
| 3 | llama3.3:latest | 70.6B | 79.42 |
| 4 | gemini-1.5-pro | Unknown | 76.74 |
| 5 | qwen3:32b | 32.8B | 75.98 |
| 6 | gemma3:27b | 27.4B | 75.06 |
| 7 | qwen3:30b | 30.5B | 74.26 |
| 8 | alibayram/medgemma:27b | 27.0B | 74.18 |
| 9 | alibayram/emre-gemma3-27b-tr-reasoning:latest | 27.0B | 73.21 |
| 10 | gemma2:27b | 27.2B | 72.1 |
| 11 | qwen3:14b | 14.8B | 71.65 |
| 12 | alibayram/doktor-gemma3:12b | 11.8B | 71.08 |
| 13 | gemma3:12b | 12.2B | 70.74 |
| 14 | aya-expanse:32b | 32.3B | 70.66 |
| 15 | llama3.1:70b | 70.6B | 70.42 |
| 16 | alibayram/turkish-gemma-9b-v0.1:latest | 9.2B | 70.34 |
| 17 | gemma2:latest | 9.2B | 69.26 |
| 18 | alibayram/metin-gemma2-9b-it-tr-dpo-v1:latest | 9.2B | 69.16 |
| 19 | mistral-small3.2:24b | 24.0B | 68.37 |
| 20 | qwen3:latest | 8.2B | 67.56 |
| 21 | **⭐ Erenyanic/qwen3.5-4b-seasoned-advice-lora (fine-tuned)** | 4B | **67.31** |
| 22 | **⭐ unsloth/Qwen3.5-4B (base)** | 4B | **67.23** |
| 23 | mistral-small:latest | 23.6B | 66.97 |
| 24 | phi4:latest | 14.7B | 65.52 |
| 25 | gemma3n:e4b | 6.9B | 63.68 |
| 26 | alibayram/gemma3n:latest | 6.9B | 63.44 |
| 27 | vanilj/Phi-4:latest | 14.7B | 62.6 |
| 28 | aya-expanse:latest | 8.0B | 62.06 |
| 29 | qwen2.5:latest | 7.6B | 61.68 |
| 30 | alibayram/medgemma:latest | 3.9B | 61.19 |
| 31 | alibayram/Qwen3-30B-A3B-Instruct-2507:latest | 30.5B | 60.84 |
| 32 | gemma3n:e2b | 4.5B | 59.95 |
| 33 | aya:35b | 35.0B | 59.94 |
| 34 | Defne-llama3.1-8B:latest | 8.0B | 57.24 |
| 35 | qwen2:latest | 7.6B | 55.82 |
| 36 | ytu-ce-cosmos-Turkish-Llama-8b-DPO-v0-1:latest | 8.0B | 54.94 |
| 37 | deepseek-r1:8b | 8.2B | 54.87 |
| 38 | alibayram/doktorllama3-cosmos:latest | 8.0B | 53.15 |
| 39 | alibayram/doktorllama3:latest | 8.0B | 53.06 |
| 40 | Metin-LLaMA-3-8B-Instruct-TR-DPO:latest | 8.0B | 52.39 |
| 41 | llama3:latest | 8.0B | 52.23 |
| 42 | alibayram/erurollm-9b-instruct:latest | 9.2B | 51.29 |
| 43 | deepseek-r1:14b | 14.8B | 49.48 |
| 44 | gemma2:2b | 2.6B | 48.37 |
| 45 | mistral-nemo:latest | 12.2B | 46.89 |
| 46 | llama3.2:latest | 3.2B | 44.95 |
| 47 | gemma3:1b | 999.89M | 42.74 |
| 48 | gemma3:4b | 4.3B | 42.74 |
| 49 | nemotron-mini:latest | 4.2B | 37.42 |
| 50 | llama3.1:latest | 8.0B | 35.11 |
| 51 | openchat:latest | 7B | 33.9 |
| 52 | mistral:7b | 7.2B | 32.73 |
| 53 | phi3.5:latest | 3.8B | 29.37 |
| 54 | cere-llama-3-8b-tr:latest | 8.0B | 27.58 |
| 55 | Trendyol-LLM-8b-chat-v2.0:latest | 8.0B | 27.58 |
| 56 | Kocdigital-LLM-8B:latest | 8.0B | 27.47 |
| 57 | zephyr:latest | 7B | 27.31 |
| 58 | ahmets/gemma3-4b-finetuned:latest | 3.9B | 24.16 |
| 59 | CBDDO-LLM-8B-Instruct-v1:latest | 8.0B | 23.81 |
| 60 | phi3:latest | 3.8B | 22.89 |
| 61 | qwen3:0.6b | 751.63M | 21.65 |
| 62 | qwen2.5:0.5b | 494.03M | 21.23 |
| 63 | Turkcell-LLM-7b-v1:latest | 7.4B | 19.5 |
| 64 | tinyllama:latest | 1B | 19.44 |
| 65 | Doktor-Llama-3-8b:latest | 6.8B | 19.23 |
| 66 | llama-3.1-openhermes-tr:latest | 8.0B | 18.81 |
| 67 | Morfoz-LLM-8b-v1.0:latest | 8.0B | 18.81 |
| 68 | NVIDIA-Llama3-ChatQA-1.5-8B:latest | 8.0B | 18.81 |

</details>

<details><summary><b>Per-section comparison (top 15 most-improved sections)</b></summary>

| Section | Base | Fine-tuned | Diff |
|---|---|---|---|
| İşletme Yönetimi | 62.0 | 69.0 | 7.0 |
| Acil Durum ve Afet Yönetimi | 74.0 | 79.0 | 5.0 |
| Çalışma Ekonomisi ve Endüstri İlişkileri | 56.0 | 61.0 | 5.0 |
| Turizm ve Otel İşletmeciliği | 72.0 | 76.0 | 4.0 |
| Üniversite Giriş Sınavı Temel Bilimler | 55.0 | 59.0 | 4.0 |
| Emlak ve Emlak Yönetimi | 65.0 | 68.0 | 3.0 |
| Yaşlı Bakımı | 69.0 | 72.0 | 3.0 |
| Siyer | 55.0 | 58.0 | 3.0 |
| Radyo ve Televizyon Programcılığı | 71.0 | 74.0 | 3.0 |
| Uluslar Arası İlişkiler | 68.0 | 71.0 | 3.0 |
| Kültürel Miras ve Turizm | 68.0 | 71.0 | 3.0 |
| Menkul Kıymetler ve Sermaye Piyasası | 61.0 | 64.0 | 3.0 |
| İnsan Kaynakları Yönetimi | 67.0 | 70.0 | 3.0 |
| Dini Bilgiler | 74.0 | 76.0 | 2.0 |
| Sosyal Hizmet | 63.0 | 65.0 | 2.0 |

</details>

## 🍳 Custom Domain Benchmark — Seasoned Advice (held-out)

A benchmark built specifically for this model's fine-tuned domain (bilingual cooking/food-science advice), evaluated on **100 held-out question/answer pairs** (50 English, 50 Turkish) scraped fresh from [cooking.stackexchange.com](https://cooking.stackexchange.com) — verified to have zero overlap with the 500 pairs used in training (see [dataset provenance](https://huggingface.co/datasets/Erenyanic/seasoned-advice-dataset)). Thinking mode was left on (the model's trained persona); the `<think>` block was stripped before scoring against the real, human-written reference answer.

### Semantic similarity to reference answer

| Model | Overall | English | Turkish |
|---|---|---|---|
| Base — `unsloth/Qwen3.5-4B` | 0.583 | 0.584 | 0.582 |
| Fine-tuned — `qwen3.5-4b-seasoned-advice-lora` | 0.662 | 0.644 | 0.679 |

### LLM-judge — blind pairwise comparison

DeepSeek (`deepseek-v4-pro`) judged each of the 100 questions blind, with candidate order randomized, on practical correctness, food-safety accuracy, actionable specificity, and tone.

| Outcome | Count | Share |
|---|---|---|
| Fine-tuned wins | 44 | 44% |
| Base wins | 46 | 46% |
| Ties | 10 | 10% |

### Interpretation

**The two metrics disagree, and that disagreement is the result.**

Semantic similarity to the human reference rose by +0.079 (0.583 to 0.662), and the gain holds in both languages — +0.061 in English, +0.097 in Turkish. The fine-tuned model's answers land measurably closer to the human ones.

The judge, meanwhile, found no quality difference: 44 wins out of 90 decisive comparisons (48.9%, two-sided binomial p = 0.92) is indistinguishable from a coin flip. That sample is small enough to bound the effect rather than rule it out — a genuine 55% win rate would have been detected only about 15% of the time — so this is evidence of no *large* quality gap, not proof of none.

Together they describe what a 500-example fine-tune on a style-consistent corpus should do: the adapter moved the answers towards the dataset's content and register without making them better or worse as cooking advice. The base model already answers cooking questions competently, leaving little quality headroom; what it lacked was this corpus's particular voice. The larger Turkish gain fits Turkish being the thinner side of the base model's coverage. Read with the MMLU result above, all three measurements agree: specialization shifted style, preserved general knowledge, and traded away no answer quality.

*Caveat on method:* a single LLM judge is a cheap proxy for human preference, not a substitute. Position bias was controlled by randomizing candidate order, and judge and candidates come from different model families, but verbosity bias was not controlled and no human validation was run. The similarity metric is reported alongside it for that reason.
