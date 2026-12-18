"""
Summarization of Russian news with DeepSeek-R1-Distill (optimized pipeline, small model by default).

Install the dependencies once, outside this script:
    pip install -U transformers accelerate bitsandbytes evaluate nltk rouge_score sacrebleu

Expects a dataframe `df` with the columns 'text' and 'summary'
(the combined Gazeta dataset built in the earlier notebook cells).
"""

import gc
import importlib.util

import evaluate
import nltk
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
# Smaller model = much faster download and load. Options (roughly by size):
#   "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"   ~3.5 GB  fastest, weakest Russian
#   "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"    ~16 GB   good speed/quality balance (default)
#   "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"    ~30 GB   better quality, slower
#   "deepseek-ai/DeepSeek-R1-Distill-Llama-70B"   ~140 GB  original (use USE_4BIT = True)
MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"
# 4-bit quantization saves GPU memory but adds time at load; use it only if the model
# does not fit in GPU memory in 16-bit (about 2 GB per 1B parameters)
USE_4BIT = False
SAMPLE_SIZE = 60          # number of articles to summarize
BATCH_SIZE = 8            # reduced automatically on out-of-memory errors
MAX_TEXT_TOKENS = 1500    # the article is truncated to this many tokens (the prompt never is)
MAX_NEW_TOKENS = 256      # maximum summary length in tokens
SEED = 42
OUTPUT_CSV = "deepseek_summarization_results.csv"

nltk.download("punkt", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# ----------------------------------------------------------------------------
# Model setup
# ----------------------------------------------------------------------------
def setup_deepseek_model(model_id=MODEL_ID):
    """Set up the DeepSeek model (optionally with 4-bit NF4 quantization)"""
    # bfloat16 where supported (Ampere+), otherwise float16 (e.g. T4)
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    quantization_config = None
    if USE_4BIT:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )

    # Use FlashAttention if it is installed, otherwise PyTorch SDPA
    attn_implementation = "flash_attention_2" if importlib.util.find_spec("flash_attn") else "sdpa"

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"  # required for batched generation with decoder-only models
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model ({attn_implementation} attention)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=dtype,
        quantization_config=quantization_config,
        attn_implementation=attn_implementation,
        low_cpu_mem_usage=True,
    )
    model.eval()

    return model, tokenizer


# ----------------------------------------------------------------------------
# Prompting
# ----------------------------------------------------------------------------
def create_deepseek_prompt(text):
    """Create a prompt for summarization"""
    return (
        "Ты - эксперт по созданию кратких содержаний. Создай информативное резюме "
        "следующего текста на русском языке в 2-3 предложениях, выделяя ключевые моменты.\n\n"
        f"Текст:\n{text}\n\n"
        "Краткое содержание:"
    )


def build_prompt(text, tokenizer, max_text_tokens=MAX_TEXT_TOKENS):
    """Truncate the article (not the prompt) and wrap it in the chat template"""
    ids = tokenizer(
        text, add_special_tokens=False, truncation=True, max_length=max_text_tokens
    )["input_ids"]
    text = tokenizer.decode(ids, skip_special_tokens=True)

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": create_deepseek_prompt(text)}],
        tokenize=False,
        add_generation_prompt=True,
    )

    # R1-distilled models first "think" inside <think>...</think>, which wastes the token
    # budget on summarization. Prefill an empty reasoning block to skip that phase.
    stripped = prompt.rstrip()
    if stripped.endswith("<think>"):
        return stripped + "\n\n</think>\n\n"
    return prompt + "<think>\n\n</think>\n\n"


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------
def _generate_batch(model, tokenizer, prompts, max_new_tokens):
    """Generate summaries for one batch of prompts"""
    batch = tokenizer(
        prompts, return_tensors="pt", padding=True, add_special_tokens=False
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,      # greedy decoding: faster and reproducible
            temperature=None,     # avoid warnings from the model's default sampling config
            top_p=None,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode only the newly generated tokens (no need to strip the prompt afterwards)
    new_tokens = outputs[:, batch["input_ids"].shape[1]:]
    return [s.strip() for s in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]


def deepseek_summarization(
    df,
    model,
    tokenizer,
    sample_size=SAMPLE_SIZE,
    max_new_tokens=MAX_NEW_TOKENS,
    batch_size=BATCH_SIZE,
):
    """Generate summaries using DeepSeek (batched, sorted by length, OOM-safe)"""
    sample_df = df.sample(sample_size, random_state=SEED).copy()
    texts = sample_df["text"].tolist()

    print(f"Generating summaries for {len(texts)} texts...")
    prompts = [build_prompt(t, tokenizer) for t in texts]

    # Longest prompts first: padding is minimized and any out-of-memory error shows up
    # immediately, so the batch size is corrected at the very beginning
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]), reverse=True)
    summaries = [""] * len(prompts)

    pos, bs = 0, batch_size
    while pos < len(order):
        idx = order[pos:pos + bs]
        try:
            decoded = _generate_batch(model, tokenizer, [prompts[i] for i in idx], max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if bs == 1:
                print(f"Out of memory on text {idx[0] + 1}, skipping it")
                decoded = [""]
            else:
                bs = max(1, bs // 2)
                print(f"Out of memory, reducing batch size to {bs}")
                continue
        except Exception as e:
            print(f"Error processing texts {[i + 1 for i in idx]}: {e}")
            decoded = [""] * len(idx)

        for i, summary in zip(idx, decoded):
            summaries[i] = summary

        pos += len(idx)
        print(f"Processed {pos}/{len(order)}")

    sample_df["generated_summary"] = summaries
    return sample_df


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def compute_metrics(result_df):
    """Compute ROUGE, BLEU and METEOR and print statistics and examples"""
    required = {"text", "summary", "generated_summary"}
    if not required.issubset(result_df.columns):
        print("Required columns are missing from the DataFrame")
        return

    print("\nComputing quality metrics...")
    result_df = result_df.reset_index(drop=True)

    # Filter out empty results
    valid_mask = result_df["generated_summary"].fillna("").str.len() > 0
    valid_predictions = result_df.loc[valid_mask, "generated_summary"].tolist()
    valid_references = result_df.loc[valid_mask, "summary"].tolist()

    if not valid_predictions:
        print("No valid generated summaries to compute metrics")
        print("All generated summaries:")
        for idx, row in result_df.iterrows():
            print(f"Text {idx + 1}: {row['generated_summary']}")
        return

    rouge = evaluate.load("rouge")
    bleu = evaluate.load("bleu")
    meteor = evaluate.load("meteor")

    rouge_results = rouge.compute(
        predictions=valid_predictions, references=valid_references, use_stemmer=True
    )
    bleu_results = bleu.compute(
        predictions=valid_predictions, references=[[ref] for ref in valid_references]
    )
    meteor_results = meteor.compute(
        predictions=valid_predictions, references=valid_references
    )

    print("\nMETRIC RESULTS:")
    print("ROUGE:")
    for key, value in rouge_results.items():
        print(f"  {key}: {value:.4f}")
    print(f"\nBLEU: {bleu_results['bleu']:.4f}")
    print(f"METEOR: {meteor_results['meteor']:.4f}")

    print("\nSTATISTICS:")
    print(f"Total texts: {len(result_df)}")
    print(f"Successfully generated: {len(valid_predictions)}")
    print(f"Average source text length: {result_df['text'].str.len().mean():.0f} chars.")
    print(f"Average reference length: {result_df['summary'].str.len().mean():.0f} chars.")
    print(f"Average summary length: {result_df['generated_summary'].str.len().mean():.0f} chars.")

    print("\nACTUAL RESULTS:")
    for idx, row in result_df[valid_mask].head(5).iterrows():
        print(f"\n--- Example {idx + 1} ---")
        print(f"Original: {row['text'][:150]}...")
        print(f"Reference: {row['summary']}")
        print(f"Generated: {row['generated_summary']}")


# ----------------------------------------------------------------------------
# Main execution flow
# ----------------------------------------------------------------------------
def main(df):
    print(f"Loading {MODEL_ID} model...")
    model, tokenizer = setup_deepseek_model()  # on failure the exception stops the run
    print("Model loaded successfully!")

    try:
        print("\nStarting summary generation...")
        result_df = deepseek_summarization(df, model, tokenizer)
    finally:
        # Free up memory even if generation fails
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("GPU memory cleared")

    compute_metrics(result_df)

    # Save the results (utf-8-sig so Excel displays Russian text correctly)
    result_df[["text", "summary", "generated_summary"]].to_csv(
        OUTPUT_CSV, index=False, encoding="utf-8-sig"
    )
    print(f"Results saved to {OUTPUT_CSV}")
    return result_df


if __name__ == "__main__":
    # `df` is the combined Gazeta dataframe from the earlier notebook cells
    result_df = main(df)
