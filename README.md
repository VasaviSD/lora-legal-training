# LoRA Legal Training Repository

Train LoRA (Low-Rank Adaptation) adapters on legal data using Qwen2.5-7B-Instruct with chain-of-thought reasoning for improved legal question answering.

## Repository Structure

```
lora-legal-training/
├── dataset/
│   ├── generate_data.py          # Generate training data from USLawQA
│   └── README.md                  # Dataset generation guide
├── scripts/
│   ├── train_lora.py              # Train LoRA adapters
│   └── extract_lora_adapters.py   # Extract LoRA adapters from checkpoints
├── data/
│   ├── train.jsonl                # Downloaded USLawQA data
│   └── legal_data.jsonl           # Generated training data
├── adapters/                      # Output: LoRA adapters (safetensors)
├── checkpoints/                   # Output: Training checkpoints
├── models_gguf/                   # Output: GGUF LoRA adapters
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Quick Start

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Download Dataset

Download the USLawQA dataset from Hugging Face:

```python
from datasets import load_dataset

# Download dataset
dataset = load_dataset("ArchitRastogi/USLawQA")

# Save to data folder
dataset['train'].to_json("data/train.jsonl")
```

**Dataset Source**: [https://huggingface.co/datasets/ArchitRastogi/USLawQA](https://huggingface.co/datasets/ArchitRastogi/USLawQA)

### Step 3: Generate Training Data

Run the data generation script to create chain-of-thought training data:

```bash
python dataset/generate_data.py
```

This will:
- Load legal texts from `data/train.jsonl`
- Generate realistic legal scenarios with reasoning chains
- Save training data to `data/legal_data.jsonl`

**Output format:**
```json
{
  "original_text": "Legal text...",
  "question": "Legal scenario question",
  "chain_of_thought": "Step-by-step reasoning",
  "answer": "Final answer"
}
```

For detailed information about the dataset generation process, see [`dataset/README.md`](dataset/README.md).

### Step 4: Train LoRA Adapters

```bash
python scripts/train_lora.py
```

**Training Configuration:**
- Model: Qwen2.5-7B-Instruct
- LoRA rank: 32
- Batch size: 2 per device
- Gradient accumulation: 4 steps
- Learning rate: 2e-4
- Max sequence length: 4096

Checkpoints are saved to `checkpoints/` every 625 steps.

### Step 5: Extract LoRA Adapters

Extract the adapters from training checkpoints:

```bash
python scripts/extract_lora_adapters.py
```

Edit the script to specify which checkpoints to extract:

```python
checkpoints = [
    ("checkpoints/checkpoint-625",  "adapters/legal_adapters_5k"),
    ("checkpoints/checkpoint-1250", "adapters/legal_adapters_10k"),
]
```

Output: `adapters/legal_adapters_*/adapter_model.safetensors`

### Step 6: Convert to GGUF Format

Install llama.cpp:

```bash
cd ..
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
pip install -r requirements.txt
```

Convert adapters to GGUF:

```bash
python convert_lora_to_gguf.py ../lora-legal-training/adapters/legal_adapters_10k \
    --outtype f16 \
    --outfile ../lora-legal-training/models_gguf/legal_lora_adapter_10k.gguf
```

### Step 7: Download Base Model

Download the Qwen2.5-7B-Instruct model in GGUF format:

```bash
pip install huggingface_hub
huggingface-cli download bartowski/Qwen2.5-7B-Instruct-GGUF \
    Qwen2.5-7B-Instruct-Q8_0.gguf \
    --local-dir . --local-dir-use-symlinks False
```

### Step 8: Run Inference

Start the llama.cpp server with your LoRA adapter:

```bash
cd ../llama.cpp
./server \
    -m Qwen2.5-7B-Instruct-Q8_0.gguf \
    --lora ../lora-legal-training/models_gguf/legal_lora_adapter_10k.gguf \
    --port 8080 \
    -c 4096
```

Test with curl:

```bash
curl http://localhost:8080/completion \
    -H "Content-Type: application/json" \
    -d '{
      "prompt": "User: Can a corporation be considered a person under the law?\n\nAssistant:",
      "n_predict": 512,
      "temperature": 0.7
    }'
```

Or use Python:

```python
import requests

response = requests.post(
    "http://localhost:8080/completion",
    json={
        "prompt": "User: Can a corporation be considered a person under the law?\n\nAssistant:",
        "n_predict": 512,
        "temperature": 0.7
    }
)
print(response.json()["content"])
```

## Chain-of-Thought Reasoning

This repository uses chain-of-thought (CoT) prompting to enhance legal reasoning capabilities. The training data includes intermediate reasoning steps following the IRAC framework:

1. **Issue**: Identify the legal question
2. **Rule**: State the applicable legal rule
3. **Application**: Apply the rule to the scenario
4. **Conclusion**: Reach a reasoned conclusion

This approach improves model performance on complex legal reasoning tasks [1].

## Training Parameters

Customize training in `scripts/train_lora.py`:

- **LoRA rank (r)**: 32 (higher = more capacity)
- **LoRA alpha**: 16 (scaling factor)
- **Batch size**: 2 per device
- **Learning rate**: 2e-4
- **Max sequence length**: 4096
- **Save steps**: 625 (checkpoint frequency)

## Troubleshooting

### Out of Memory

Reduce batch size or sequence length:

```python
per_device_train_batch_size = 1
max_seq_length = 2048
```

### Generation Issues

Adjust model or token limits in `dataset/generate_data.py`:

```python
MODEL_PATH = "mlx-community/Llama-3.2-3B-Instruct-4bit"
max_tokens = 600
```

### Inference Issues

Verify file paths:

```bash
ls ../llama.cpp/Qwen2.5-7B-Instruct-Q8_0.gguf
ls models_gguf/legal_lora_adapter_10k.gguf
```

## References

[1] Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q., & Zhou, D. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. *arXiv preprint arXiv:2201.11903*. https://arxiv.org/abs/2201.11903

## Acknowledgments

- [USLawQA Dataset](https://huggingface.co/datasets/ArchitRastogi/USLawQA) by Archit Rastogi
- [Unsloth](https://github.com/unslothai/unsloth) for efficient LoRA training
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for GGUF conversion and inference
- [Qwen](https://github.com/QwenLM/Qwen) for the base model

## License

Please check the licenses of:
- Qwen2.5-7B-Instruct model
- USLawQA dataset (Apache 2.0)
- Unsloth library
- llama.cpp
