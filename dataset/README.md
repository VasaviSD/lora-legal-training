# Dataset Generation Guide

This folder contains the data generation script that creates high-quality training data from the USLawQA dataset using chain-of-thought reasoning.

## Overview

The `generate_data.py` script:
1. Downloads the USLawQA dataset from Hugging Face
2. Uses a local LLM to generate synthetic legal scenarios with chain-of-thought reasoning
3. Creates structured training data in `data/legal_data.jsonl`

## What is Chain-of-Thought?

Chain-of-thought (CoT) prompting is a technique that improves language model reasoning by generating intermediate reasoning steps before arriving at a final answer. This approach has been shown to significantly enhance model performance on complex reasoning tasks [1].

In our legal training context, the chain-of-thought helps the model:
- Break down complex legal questions into structured steps
- Apply legal rules systematically (Issue → Rule → Application → Conclusion)
- Provide transparent, explainable reasoning
- Arrive at well-justified answers

## Dataset: USLawQA

**Source**: [ArchitRastogi/USLawQA](https://huggingface.co/datasets/ArchitRastogi/USLawQA)

- **License**: Apache 2.0
- **Size**: 55k samples
- **Domain**: US Law, Civil Code

The dataset contains legal text from the United States Civil Code structured as `<Title>.<Chapter>.<Section>`.

## Setup

Install required dependencies:

```bash
pip install mlx-lm datasets tqdm
```

## Usage

### Step 1: Download USLawQA Dataset

Download the dataset and save it to `data/train.jsonl`:

```python
from datasets import load_dataset

# Load dataset
dataset = load_dataset("ArchitRastogi/USLawQA")

# Save train split
dataset['train'].to_json("data/train.jsonl")
```

Or use the command line:

```bash
huggingface-cli download ArchitRastogi/USLawQA --repo-type dataset
```

### Step 2: Generate Training Data

Run the data generation script:

```bash
python dataset/generate_data.py
```

**What it does:**
- Loads each legal text from `data/train.jsonl`
- Uses Llama-3.2-3B-Instruct to generate:
  - A realistic legal scenario/question
  - Step-by-step reasoning chain
  - A final answer
- Saves each generated sample immediately to `data/legal_data.jsonl`

**Configuration:**

You can customize the model and output paths in `generate_data.py`:

```python
MODEL_PATH = "mlx-community/Llama-3.2-3B-Instruct-4bit"  # Change model here
OUTPUT_FILE = "data/legal_data.jsonl"  # Change output path here
```

## Output Format

The generated training data has the following structure:

```json
{
  "original_text": "The legal text from US Civil Code...",
  "question": "A hypothetical legal scenario based on the text",
  "chain_of_thought": "1. Issue: ... 2. Rule: ... 3. Application: ... 4. Conclusion: ...",
  "answer": "The final answer to the legal question"
}
```

**Example:**

```json
{
  "original_text": "The term 'domestic animal' includes dogs, cats, and farm livestock. It does not include wild animals kept as pets.",
  "question": "My neighbor keeps a pet tiger in his backyard. Is this considered a 'domestic animal' under the law?",
  "chain_of_thought": "1. Issue: We must determine if a pet tiger fits the definition of 'domestic animal'. 2. Rule: The text explicitly includes dogs, cats, and livestock, but excludes 'wild animals kept as pets'. 3. Application: A tiger is a wild animal. Even though it is kept as a pet in a backyard, the exclusion applies. 4. Conclusion: The tiger is not a domestic animal.",
  "answer": "No, a pet tiger is not considered a 'domestic animal'. The law explicitly excludes wild animals kept as pets, regardless of their living situation."
}
```

## Key Features

- **Streaming saves**: Each generated sample is written immediately to avoid data loss
- **Error handling**: Skips malformed JSON and generation failures
- **Resume capability**: Runs can be resumed by adjusting the slice index in the script
- **Progress tracking**: Uses tqdm for real-time progress updates

## Notes

- Generation can take several hours depending on dataset size
- The script appends to existing files, so you can resume interrupted runs
- Adjust `max_tokens` in the script if responses are cut off
- The model generates synthetic scenarios while staying faithful to the legal text

## Next Steps

After generating the training data:

1. Verify the output: `head data/legal_data.jsonl`
2. Check file size: `ls -lh data/legal_data.jsonl`
3. Proceed to training (see main README)

## References

[1] Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. *arXiv preprint arXiv:2201.11903*. https://arxiv.org/abs/2201.11903

## Contact

For questions about the USLawQA dataset:
- **Archit Rastogi**: architrastogi20@gmail.com

For questions about data generation, see the main repository README.
