# 📊 LegalBench Benchmarking for CounselGPT

This folder contains the full benchmarking pipeline used to evaluate **CounselGPT** against the **LegalBench** benchmark suite.
The benchmark compares:

* **LoRA-fine-tuned legal model** → results in `./lora/`
* **Base (non-LoRA) model** → results in `./without_lora/`

Both runs generate a `summary.csv` containing per-task accuracy, average latency, throughput, and number of samples evaluated.

---

## 🏛️ What is LegalBench?

**LegalBench** is a standardized collection of 40+ tasks designed to evaluate language models on core legal reasoning abilities.

Tasks include:

* Contract understanding
* Definition extraction
* Case-law citation reasoning
* UCC vs. common law distinctions
* Privacy policy entailment
* Supreme Court oral argument reasoning
* Statutory interpretation
* Regulatory compliance

LegalBench official repo:
🔗 [https://hazyresearch.stanford.edu/legalbench/](https://hazyresearch.stanford.edu/legalbench/)
Dataset source:
🔗 [https://huggingface.co/datasets/nguha/legalbench](https://huggingface.co/datasets/nguha/legalbench)

---

## 📂 Repository Structure

```
benchmark/
│── benchmark.py          # Main script to run LegalBench evaluation
│── README.md             # This file
│
├── lora/                 # Results when model is fine-tuned using LoRA
│   ├── *.csv             # Per-task CSVs
│   └── summary.csv       # Global summary for LoRA run
│
├── without_lora/         # Results with the base model
│   ├── *.csv             # Per-task CSVs
│   └── summary.csv       # Global summary for non-LoRA run
│
└── legalbench/           # Required benchmark task definitions (user must clone)
```

---

## ⚙️ Installation & Setup

### 1. Clone This Repository

```bash
git clone https://github.com/<your-repo>/lora-legal-training.git
cd lora-legal-training/benchmark
```

### 2. Clone LegalBench Next to This Folder

LegalBench **is NOT included inside the repo** for size/licensing reasons.
You *must* clone it manually:

```bash
git clone https://github.com/HazyResearch/legalbench.git
```

Your structure should look like:

```
lora-legal-training/
│── benchmark/
│── legalbench/      <-- must sit here
```

---

## 📦 Required Python Packages

Install dependencies:


```bash
pip install datasets pandas numpy requests scikit-learn evaluate tqdm
```

---

## ▶️ Running the Benchmark

From inside `benchmark/`:

```bash
python3 benchmark.py
```

The script will:

1. Load each LegalBench task.
2. Generate prompts.
3. Call deployed CounselGPT API.
4. Compute accuracy.
5. Write per-task CSVs.
6. Continuously update `summary.csv`.

---

## 📈 Where Do You See the Scores?

### **LoRA run**

```
benchmark/lora/summary.csv
```

### **Non-LoRA run**

```
benchmark/without_lora/summary.csv
```

Each `summary.csv` contains:

* `task` – name of the LegalBench task
* `score` – task accuracy
* `avg_latency` – mean response time
* `throughput` – samples/sec
* `num_samples` – number of test examples

Each folder also contains **individual task CSVs**, containing:

* Prompt text
* Model prediction
* Ground-truth label
* Latency

---

## 📌 API Dependency

This benchmark **does not run the model locally since testing time alone takes 2 - 4 hours depending upon your GPU.**.
It requires a deployed CounselGPT API endpoint.

Modify inside `benchmark.py`:

```python
API_URL = "https://YOUR_DEPLOYED_URL/infer"
```

---

## 🧠 What This Benchmark Measures

LegalBench evaluates:

* **Definition detection**
* **Term extraction**
* **Contractual entailment**
* **Case citation correctness**
* **Logical reasoning**
* **Statutory interpretation**
* **Regulatory compliance Q&A**

This allows comparing:

* How LoRA specialization affects performance
* Which legal domains benefit from fine-tuning

---

## 👍 Summary

This folder provides a full automated pipeline to evaluate:

* **Base Qwen model**
* **LoRA-fine-tuned legal model**

using the industry-standard **LegalBench** suite.
All results are organized cleanly under:

```
/benchmark/lora
/benchmark/without_lora
```

---
