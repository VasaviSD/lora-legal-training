import os
import sys
import time
import json
import requests
import datasets
import numpy as np
import pandas as pd

# Add legalbench folder to path
LEGALBENCH_PATH = os.path.join(os.path.dirname(__file__), "..", "legalbench")
sys.path.append(LEGALBENCH_PATH)

from utils import generate_prompts
from evaluation import evaluate

API_URL = "https://counselgpt-mathesh.nrp-nautilus.io/infer"
OUTPUT_DIR = "results_full"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------------------------
#   1. CLEAN TASK LIST (VALID ONLY)
# ----------------------------------------------------------
VALID_TASKS = [
    "abercrombie",
    "hearsay",
    "consumer_contracts_qa",
    "citation_prediction_classification",
    "contract_nli_confidentiality_of_agreement",
    "contract_nli_explicit_identification",
    "contract_nli_inclusion_of_verbally_conveyed_information",
    "contract_nli_limited_use",
    "contract_nli_notice_on_compelled_disclosure",
    "contract_nli_permissible_copy",
    "contract_nli_sharing_with_employees",
    "contract_nli_permissible_post-agreement_possession",
    "case_hold",
    "scotus",
    "definition_extraction",
    "rule_qa",
    "ucc_v_common_law"
]


# ----------------------------------------------------------
#   2. OUTPUT EXTRACTION FIX (CRITICAL)
# ----------------------------------------------------------
def extract_clean_answer(text: str):
    """
    Extract only the final answer line from Qwen output,
    removing examples, explanation, and prompt echoes.
    """

    if not text:
        return ""

    # Use last "A:" occurrence
    if "A:" in text:
        candidate = text.split("A:")[-1].strip()
    else:
        candidate = text.strip().splitlines()[-1]

    # Normalize spacing / punctuation
    candidate = candidate.replace(".", "").replace(",", "").strip().lower()

    # Normalize common legal labels
    mapping = {
        "yes": "yes",
        "no": "no",
        "entailment": "entail",
        "entails": "entail",
        "contradiction": "contradict",
        "neutral": "neutral",
        "a": "a", "b": "b", "c": "c", "d": "d", "e": "e",
    }

    if candidate in mapping:
        return mapping[candidate]

    # fallback: first token
    return candidate.split()[0]


# ----------------------------------------------------------
#   3. COUNSELGPT API CALL
# ----------------------------------------------------------
def call_counselgpt(prompt: str):
    payload = {
        "prompt": prompt,
        "max_tokens": 64,     # Lower to avoid 422 errors
        "use_gpu": True,
        "use_cache": False,
        "model_name": "qwen"
    }

    r = requests.post(API_URL, json=payload, timeout=60)
    r.raise_for_status()

    raw = r.json()["response"]
    return extract_clean_answer(raw)


# ----------------------------------------------------------
#   4. IDENTIFY ANSWER COLUMN
# ----------------------------------------------------------
def extract_answer_column(df):
    for col in ["answer", "label"]:
        if col in df.columns:
            return df[col].astype(str).str.lower().tolist()

    # CaseHold: uses 'correct_answer'
    if "correct_answer" in df.columns:
        return df["correct_answer"].astype(str).str.lower().tolist()

    raise ValueError(f"No answer column found in dataframe columns {df.columns}")


# ----------------------------------------------------------
#   5. RUN ONE TASK
# ----------------------------------------------------------
def run_task(task):
    print(f"\n======= Running Task: {task} =======")

    dataset = datasets.load_dataset("nguha/legalbench", task, trust_remote_code=True)
    df = dataset["test"].to_pandas()

    # Load prompt template
    template_path = os.path.join(LEGALBENCH_PATH, "tasks", task, "base_prompt.txt")
    with open(template_path, "r") as f:
        template = f.read()

    prompts = generate_prompts(template, df)
    predictions = []
    latencies = []

    for i, prompt in enumerate(prompts):
        t0 = time.time()
        try:
            out = call_counselgpt(prompt)
        except Exception as e:
            print(f"ERROR @ sample {i}: {e}")
            out = ""
        lat = time.time() - t0

        predictions.append(out)
        latencies.append(lat)

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(prompts)} completed (lat={lat:.2f}s)")

    answers = extract_answer_column(df)
    score = evaluate(task, predictions, answers)

    # Save per-sample results
    pd.DataFrame({
        "prompt": prompts,
        "prediction": predictions,
        "answer": answers,
        "latency": latencies
    }).to_csv(f"{OUTPUT_DIR}/{task}.csv", index=False)

    return {
        "task": task,
        "score": float(score),
        "avg_latency": float(np.mean(latencies)),
        "throughput": float(len(latencies) / sum(latencies)),
        "num_samples": len(prompts)
    }


# ----------------------------------------------------------
#   6. MAIN LOOP — WITH LIVE summary.csv UPDATES
# ----------------------------------------------------------
def run_all():
    summary_path = f"{OUTPUT_DIR}/summary.csv"

    all_results = []

    for task in VALID_TASKS:
        try:
            res = run_task(task)
            all_results.append(res)

            # Live update summary every task
            pd.DataFrame(all_results).to_csv(summary_path, index=False)
            print(f"[SUMMARY UPDATED] {summary_path}")

        except Exception as e:
            print(f"[TASK FAILED] {task}: {e}")

            all_results.append({
                "task": task,
                "score": None,
                "avg_latency": None,
                "throughput": None,
                "num_samples": None,
                "error": str(e)
            })
            pd.DataFrame(all_results).to_csv(summary_path, index=False)

    print("\n======= ALL TASKS COMPLETE =======")
    print(f"Final summary saved to: {summary_path}")


if __name__ == "__main__":
    run_all()
