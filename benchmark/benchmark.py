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
# ==========================================================
# 1. TASKS WE WILL RUN
# ==========================================================
VALID_TASKS = [
    "abercrombie",
    "hearsay",

    # Contract NLI (5 tasks)
    "contract_nli_confidentiality_of_agreement",
    "contract_nli_explicit_identification",
    "contract_nli_inclusion_of_verbally_conveyed_information",
    "contract_nli_limited_use",
    "contract_nli_notice_on_compelled_disclosure",

    "contract_qa",

    # Consumer / Privacy
    "consumer_contracts_qa",
    "privacy_policy_entailment",
    "privacy_policy_qa",

    # Case law reasoning
    "citation_prediction_classification",

    # Definition tasks
    "definition_extraction",
    "definition_classification",

    # Textualism
    "textualism_tool_plain",
    "textualism_tool_dictionaries",

    # UCC vs Common Law
    "ucc_v_common_law",
    
    "diversity_1",

    "legal_reasoning_causality",
    "successor_liability",
    "insurance_policy_interpretation",
    "overruling",

    # Corporate deals (MAUD)
    "maud_general_economic_and_financial_conditions_subject_to_disproportionate_impact_modifier",

    # Supply chain
    "supply_chain_disclosure_disclosed_verification",

    # Regulatory compliance
    "telemarketing_sales_rule",

    # Supreme Court argument reasoning
    "oral_argument_question_purpose",
]



# ----------------------------------------------------------
#   2. OUTPUT CLEANING
# ----------------------------------------------------------
def extract_clean_answer(text: str):
    if not text:
        return ""

    if "A:" in text:
        candidate = text.split("A:")[-1].strip()
    else:
        candidate = text.strip().splitlines()[-1]

    candidate = candidate.replace(".", "").replace(",", "").strip().lower()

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

    return candidate.split()[0]


# ----------------------------------------------------------
#   3. COUNSELGPT API CALL (SAFE, NO RETRIES)
# ----------------------------------------------------------
def call_counselgpt(prompt: str):
    """
    Send request ONCE.
    If non-200 OR missing JSON → return 'REQ_FAILED'.
    """
    payload = {
        "prompt": prompt,
        "max_tokens": 64,
        "use_gpu": True,
        "use_cache": False,
        "model_name": "qwen",
    }

    try:
        r = requests.post(API_URL, json=payload, timeout=60)

        if r.status_code != 200:
            return "REQ_FAILED"

        data = r.json()
        if "response" not in data:
            return "REQ_FAILED"

        return extract_clean_answer(data["response"])

    except Exception:
        return "REQ_FAILED"


# ----------------------------------------------------------
#   4. GET ANSWER COLUMN
# ----------------------------------------------------------
def extract_answer_column(df):
    for col in ["answer", "label"]:
        if col in df.columns:
            return df[col].astype(str).str.lower().tolist()

    if "correct_answer" in df.columns:  # CaseHold
        return df["correct_answer"].astype(str).str.lower().tolist()

    raise ValueError(f"No recognized answer column found in columns {df.columns}")


# ----------------------------------------------------------
#   5. RUN ONE TASK
# ----------------------------------------------------------
def run_task(task):
    print(f"\n======= Running Task: {task} =======")

    dataset = datasets.load_dataset("nguha/legalbench", task, trust_remote_code=True)
    df = dataset["test"].to_pandas()

    template_path = os.path.join(LEGALBENCH_PATH, "tasks", task, "base_prompt.txt")
    with open(template_path, "r") as f:
        template = f.read()

    prompts = generate_prompts(template, df)
    predictions = []
    latencies = []

    for i, prompt in enumerate(prompts):
        t0 = time.time()

        out = call_counselgpt(prompt)
        lat = time.time() - t0

        predictions.append(out)
        latencies.append(lat)

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(prompts)} completed (lat={lat:.2f}s)")

    answers = extract_answer_column(df)
    score = evaluate(task, predictions, answers)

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
#   6. MAIN — safe summary updates
# ----------------------------------------------------------
def run_all():
    summary_path = f"{OUTPUT_DIR}/summary.csv"
    all_results = []

    for task in VALID_TASKS:
        try:
            res = run_task(task)
            all_results.append(res)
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
        print(f"[SUMMARY UPDATED] {summary_path}")

    print("\n======= ALL TASKS COMPLETE =======")
    print(f"Final summary saved to: {summary_path}")


if __name__ == "__main__":
    run_all()
