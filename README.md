# LoRA Legal Training Repository

This repository contains scripts and instructions for training LoRA (Low-Rank Adaptation) adapters on legal data using Qwen2.5-7B-Instruct, extracting the adapters, converting them to GGUF format, and running inference with llama.cpp server.

## Repository Structure

```
lora-legal-training/
├── scripts/
│   ├── train_lora.py              # Main training script
│   └── extract_lora_adapters.py   # Extract LoRA adapters from checkpoints
├── data/
│   └── legal_data.jsonl           # Training data (JSONL format)
├── adapters/                      # Output: LoRA adapters (safetensors)
├── checkpoints/                   # Output: Training checkpoints
├── models_gguf/                   # Output: GGUF LoRA adapters
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Prerequisites

1. **Python 3.8+** with pip
2. **CUDA-capable GPU** (recommended for training)
3. **llama.cpp** (for GGUF conversion and inference)

## Installation

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Clone llama.cpp (for GGUF conversion and inference)

```bash
cd ..
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
pip install -r requirements.txt
```

### 3. Prepare Your Data

**Important:** The training data file (`legal_data.jsonl`, ~155MB) is **not included in this repository** because it exceeds GitHub's 100MB file size limit. See [Data Storage Options](#data-storage-options) below.

Place your training data in `data/legal_data.jsonl`. The file should be in JSONL format with the following structure:

```json
{
  "question": "Your legal question here",
  "original_text": "Legal context or text",
  "chain_of_thought": "Reasoning process",
  "answer": "Final answer"
}
```

#### Data Storage Options

For large data files (>100MB), you have several options:

**Option 1: Git LFS (GitHub Large File Storage)**
```bash
# Install Git LFS
git lfs install

# Track large files
git lfs track "data/*.jsonl"
git add .gitattributes data/legal_data.jsonl
git commit -m "Add data via Git LFS"
```
*Note: Free GitHub accounts have 1GB storage and 1GB bandwidth/month limits*

**Option 2: External Storage (Recommended)**
- **Hugging Face Datasets**: Upload to [Hugging Face Hub](https://huggingface.co/datasets)
  ```bash
  huggingface-cli upload username/legal-data data/legal_data.jsonl
  # Users download with: huggingface-cli download username/legal-data
  ```
- **Google Drive / Dropbox**: Share download link in README
- **AWS S3 / Google Cloud Storage**: For production use
- **Zenodo / Figshare**: For academic/research projects

**Option 3: Data Generation Script**
If data can be generated, provide a script that creates `data/legal_data.jsonl` from source materials.

See `data/README.md` for more details.

## Usage

### Step 1: Train LoRA Adapters

Run the training script to fine-tune the model on your legal data:

```bash
python scripts/train_lora.py
```

**What this does:**
- Loads Qwen2.5-7B-Instruct model
- Applies LoRA configuration (r=32, alpha=16)
- Trains on your legal dataset
- Saves checkpoints every 625 steps (approximately every 5k samples) to `checkpoints/`

**Training Configuration:**
- Batch size: 2 per device
- Gradient accumulation: 4 steps (effective batch size: 8)
- Learning rate: 2e-4
- Max sequence length: 4096
- Checkpoints saved at: 5k, 10k, 15k, 20k, 25k samples

**Expected Output:**
- Checkpoints will be saved in `checkpoints/checkpoint-{step_number}/`
- Training logs will show progress and loss metrics

### Step 2: Extract LoRA Adapters

After training, extract the LoRA adapters from the checkpoints:

```bash
python scripts/extract_lora_adapters.py
```

**What this does:**
- Loads each checkpoint
- Extracts only the LoRA adapter weights (not the full model)
- Saves adapters to `adapters/legal_adapters_{N}k/` folders
- Each folder contains:
  - `adapter_model.safetensors` - LoRA weights
  - `adapter_config.json` - LoRA configuration
  - Tokenizer files

**Configuration:**
Edit `scripts/extract_lora_adapters.py` to specify which checkpoints to extract:
```python
checkpoints = [
    ("checkpoints/checkpoint-625",  "adapters/legal_adapters_5k"),
    ("checkpoints/checkpoint-1250", "adapters/legal_adapters_10k"),
    # Add more as needed
]
```

### Step 3: Convert LoRA Adapters to GGUF Format

Convert the extracted adapters to GGUF format for use with llama.cpp:

```bash
cd ../llama.cpp
python convert_lora_to_gguf.py ../lora-legal-training/adapters/legal_adapters_10k \
    --outtype f16 \
    --outfile ../lora-legal-training/models_gguf/legal_lora_adapter_10k.gguf
```

**Repeat for each adapter:**
```bash
# Convert all adapters
for adapter_dir in ../lora-legal-training/adapters/legal_adapters_*; do
    adapter_name=$(basename $adapter_dir)
    python convert_lora_to_gguf.py "$adapter_dir" \
        --outtype f16 \
        --outfile "../lora-legal-training/models_gguf/${adapter_name}.gguf"
done
```

**GGUF Options:**
- `--outtype f16`: Full precision (recommended for best quality)
- `--outtype f32`: Higher precision (larger file size)
- `--outtype q8_0`: Quantized (smaller file, slight quality loss)

### Step 4: Download Base Model

Download the pre-converted Qwen2.5-7B-Instruct model in GGUF format:

**Note:** If you don't have `huggingface-cli` installed, install it first:
```bash
pip install huggingface_hub
```

Then download the model:
```bash
cd ../llama.cpp
huggingface-cli download bartowski/Qwen2.5-7B-Instruct-GGUF Qwen2.5-7B-Instruct-Q8_0.gguf --local-dir . --local-dir-use-symlinks False
```

This will download the Q8_0 quantized model to the `llama.cpp` directory. The file will be located at:
- `../llama.cpp/Qwen2.5-7B-Instruct-Q8_0.gguf`

### Step 5: Run Inference with llama.cpp Server

#### Option A: Using llama-server (Recommended)

1. **Start the server:**
   ```bash
   cd ../llama.cpp
   ./server \
       -m Qwen2.5-7B-Instruct-Q8_0.gguf \
       --lora ../lora-legal-training/models_gguf/legal_lora_adapter_10k.gguf \
       --port 8080 \
       --host 0.0.0.0 \
       -c 4096 \
       --ctx-size 4096
   ```

2. **Test with curl:**
   ```bash
   curl http://localhost:8080/completion \
       -H "Content-Type: application/json" \
       -d '{
         "prompt": "User: Can a corporation be considered a person under the law?\n\nAssistant:",
         "n_predict": 512,
         "temperature": 0.7
       }'
   ```

3. **Use with Python client:**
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

#### Option B: Using llama-cli (Command Line)

```bash
cd ../llama.cpp
./llama-cli \
    -m Qwen2.5-7B-Instruct-Q8_0.gguf \
    --lora ../lora-legal-training/models_gguf/legal_lora_adapter_10k.gguf \
    -p "User: Can a corporation be considered a person under the law?\n\nAssistant:" \
    -n 512 \
    --temp 0.7
```

#### Option C: Using Multiple LoRA Adapters (Scaling)

You can apply multiple LoRA adapters with different scaling factors:

```bash
cd ../llama.cpp
./llama-cli \
    -m Qwen2.5-7B-Instruct-Q8_0.gguf \
    --lora ../lora-legal-training/models_gguf/legal_lora_adapter_5k.gguf \
    --lora-scaled ../lora-legal-training/models_gguf/legal_lora_adapter_10k.gguf 1.0 \
    -p "User: Your question here\n\nAssistant:" \
    -n 512
```

## Configuration

### Training Parameters

Edit `scripts/train_lora.py` to customize:

- **LoRA rank (r)**: Currently 32 (higher = more capacity, more parameters)
- **LoRA alpha**: Currently 16 (scaling factor)
- **Target modules**: Which layers to apply LoRA to
- **Batch size**: Currently 2 per device
- **Learning rate**: Currently 2e-4
- **Max sequence length**: Currently 4096

### Checkpoint Strategy

The training script saves checkpoints every 625 steps (approximately every 5k samples). Adjust in `scripts/train_lora.py`:

```python
save_steps = 625  # Change this to adjust checkpoint frequency
save_total_limit = 5  # Keep last N checkpoints
```

## Troubleshooting

### Out of Memory (OOM) Errors

1. **Reduce batch size:**
   ```python
   per_device_train_batch_size = 1  # Reduce from 2
   gradient_accumulation_steps = 8  # Increase to maintain effective batch size
   ```

2. **Enable 4-bit quantization:**
   ```python
   load_in_4bit = True
   ```

3. **Reduce sequence length:**
   ```python
   max_seq_length = 2048  # Reduce from 4096
   ```

### Checkpoint Not Found

- Verify checkpoint paths in `extract_lora_adapters.py` match your actual checkpoint directories
- Check that training completed successfully
- List checkpoints: `ls checkpoints/`

### GGUF Conversion Errors

- Ensure llama.cpp is up to date: `git pull` in llama.cpp directory
- Verify adapter directory contains `adapter_model.safetensors` and `adapter_config.json`
- Check that you have write permissions in `models_gguf/`

### Inference Issues

- Verify base model exists: `ls ../llama.cpp/Qwen2.5-7B-Instruct-Q8_0.gguf`
- Check LoRA adapter path: `ls models_gguf/legal_lora_adapter_10k.gguf`
- Ensure sufficient GPU/CPU memory for inference
- For server, check firewall settings if accessing remotely
- If paths don't match, adjust relative paths based on your directory structure

## File Formats

- **JSONL**: One JSON object per line, used for training data
- **Safetensors**: Safe tensor format for LoRA weights
- **GGUF**: Format used by llama.cpp for efficient inference

## License

Please check the licenses of:
- Qwen2.5-7B-Instruct model
- Unsloth library
- llama.cpp
- Your training data

## Contributing

Feel free to submit issues or pull requests for improvements.

## Acknowledgments

- [Unsloth](https://github.com/unslothai/unsloth) for efficient LoRA training
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for GGUF conversion and inference
- [Qwen](https://github.com/QwenLM/Qwen) for the base model

