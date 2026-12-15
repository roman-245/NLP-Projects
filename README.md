# Russian News Summarization: Comparing Transformer Models

A NLP project that compares several transformer models on the task of **automatic text summarization** for Russian-language news articles. Models are evaluated on the [Gazeta summaries](https://www.kaggle.com/datasets/phoenix120/gazeta-summaries) dataset using ROUGE, BLEU and METEOR.

All work lives in a single Jupyter notebook: `nlp_title_summaries_project_en.ipynb`.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Models](#models)
- [Evaluation](#evaluation)
- [Results](#results)
- [Notebook Structure](#notebook-structure)
- [Getting Started](#getting-started)
- [Known Issues and Limitations](#known-issues-and-limitations)

## Overview

The goal is to compare different summarization approaches on the same set of news articles:

- **Abstractive** (the model writes new text): T5, GPT, LLM prompting
- **Extractive** (the model selects the most important sentences): BERT

For every model the notebook generates summaries for a random sample of articles and compares them with the reference summaries from the dataset.

## Dataset

**Gazeta summaries** (`phoenix120/gazeta-summaries`), downloaded via `kagglehub`. It consists of news articles from gazeta.ru with human-written summaries.

| Split | File | Rows |
|-------|------|------|
| Train | `gazeta_train.jsonl` | 60,964 |
| Validation | `gazeta_val.jsonl` | 6,369 |
| Test | `gazeta_test.jsonl` | 6,793 |

The three splits are concatenated into a single dataframe (74,126 rows). Columns:

| Column | Description |
|--------|-------------|
| `date` | Publication date and time |
| `url` | Article URL |
| `title` | Article title |
| `text` | Full article text (model input) |
| `summary` | Reference summary (ground truth) |

## Models

| # | Model | Type | Notes |
|---|-------|------|-------|
| 1 | [`IlyaGusev/rut5_base_sum_gazeta`](https://huggingface.co/IlyaGusev/rut5_base_sum_gazeta) | Abstractive (T5) | Batch generation, beam search (`num_beams=2`), input truncated to 400 tokens |
| 2 | [`IlyaGusev/rubert_ext_sum_gazeta`](https://huggingface.co/IlyaGusev/rubert_ext_sum_gazeta) | Extractive (BERT) | Sentence splitting with `razdel`, top-3 sentences by score, restored to original order |
| 3 | [`IlyaGusev/rugpt3medium_sum_gazeta`](https://huggingface.co/IlyaGusev/rugpt3medium_sum_gazeta) | Abstractive (GPT-3 style) | Input truncated to 600 tokens, `sep_token` prompt format; a simplified generation variant is also included |
| 4 | [`deepseek-ai/DeepSeek-R1-Distill-Llama-70B`](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-70B) | Abstractive (LLM, prompting) | 8-bit quantization via `bitsandbytes`, summarization prompt in Russian |

## Evaluation

Metrics are computed with the Hugging Face `evaluate` library:

- **ROUGE** (ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum): n-gram and longest-common-subsequence overlap
- **BLEU**: n-gram precision with brevity penalty
- **METEOR**: alignment-based metric that accounts for stems and synonyms

Each model is evaluated on a random sample drawn with `random_state=42`.

## Results

Results from the saved notebook outputs, on a sample of **10 articles** (small sample, so treat the numbers as indicative only):

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU | METEOR |
|-------|--------:|--------:|--------:|-----:|-------:|
| 1. rut5_base_sum_gazeta | 0.223 | 0.000 | 0.227 | 0.125 | 0.254 |
| 2. rubert_ext_sum_gazeta | **0.235** | 0.000 | 0.233 | 0.109 | **0.279** |
| 3. rugpt3medium_sum_gazeta | 0.102 | 0.000 | 0.102 | 0.038 | 0.208 |
| 4. DeepSeek-R1-Distill-Llama-70B | n/a | n/a | n/a | n/a | n/a |

See [Known Issues and Limitations](#known-issues-and-limitations) for why Model 4 has no valid result.

## Notebook Structure

1. **Data loading**: download the dataset with `kagglehub` and read the three `.jsonl` files with pandas
2. **Corpus building**: concatenate the splits into one dataframe
3. **Model 1** (T5): load model, batch generation function, evaluation
4. **Model 2** (BERT, extractive): sentence-level scoring, optimized extractive generation, evaluation
5. **Model 3** (GPT): generation functions (optimized and simplified), evaluation with length statistics
6. **Model 4** (DeepSeek): quantized model setup, prompt creation, generation, evaluation

## Getting Started

### Requirements

- Python 3.9+
- A GPU is strongly recommended (the saved outputs were produced on CPU for Models 1 to 3)
- For Model 4: a large GPU setup (70B parameters, even with 8-bit quantization)

### Installation

```bash
pip install pandas numpy kagglehub transformers torch evaluate nltk rouge_score razdel
pip install -U bitsandbytes   # only needed for Model 4
```

### Running

1. Open `nlp_title_summaries_project.ipynb` in Jupyter, Google Colab or Kaggle.
2. Run the cells from top to bottom.

> **Note:** The dataset paths in the notebook (`/kaggle/input/gazeta-summaries/...`) assume a Kaggle-style environment. `kagglehub.dataset_download(...)` prints the actual download path, so adjust the paths if you run the notebook elsewhere.

## Known Issues and Limitations

- **Small evaluation sample.** Models 1 to 3 are evaluated on only 10 articles, so the scores have high variance. ROUGE-2 is 0.000 for all of them, which is a sign of the tiny sample rather than a meaningful result.
- **Model 4 did not run successfully in the saved output.** The model failed to load with a `bitsandbytes` version error, and the metrics printed afterwards are identical to Model 1's, meaning they were computed on a stale `result_df` from an earlier cell. They should not be treated as DeepSeek results.
- **Cell execution order matters.** Several cells reuse the shared variables `result_df` and `sample_df`, so running cells out of order can mix results between models.
- **Language.** Comments, documentation and printed messages are in English. The DeepSeek prompt, the sample test text and the data itself remain in Russian, since the models work on Russian-language news.
