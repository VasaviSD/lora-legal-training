from unsloth import FastLanguageModel
import os

# Get the directory of this script and resolve paths relative to repo root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)

# 1. Load your trained model (or checkpoint)
# If loading a specific checkpoint, use "checkpoints/checkpoint-1250"
max_seq_length = 4096
dtype = None
load_in_4bit = False

# Define checkpoints to extract (adjust based on your training checkpoints)
checkpoints = [
    (os.path.join(REPO_ROOT, "checkpoints", "checkpoint-625"),  os.path.join(REPO_ROOT, "adapters", "legal_adapters_5k")),
    (os.path.join(REPO_ROOT, "checkpoints", "checkpoint-1250"), os.path.join(REPO_ROOT, "adapters", "legal_adapters_10k")),
    (os.path.join(REPO_ROOT, "checkpoints", "checkpoint-1875"), os.path.join(REPO_ROOT, "adapters", "legal_adapters_15k")),
    (os.path.join(REPO_ROOT, "checkpoints", "checkpoint-2500"), os.path.join(REPO_ROOT, "adapters", "legal_adapters_20k")),
    (os.path.join(REPO_ROOT, "checkpoints", "checkpoint-3125"), os.path.join(REPO_ROOT, "adapters", "legal_adapters_25k")),
]

# Ensure adapters directory exists
adapters_dir = os.path.join(REPO_ROOT, "adapters")
os.makedirs(adapters_dir, exist_ok=True)

for checkpoint_path, output_dir in checkpoints:
    if os.path.exists(checkpoint_path):
        print(f"Converting {checkpoint_path} -> {output_dir}...")
        
        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        
        # Load the specific checkpoint
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name = checkpoint_path, # Load from local folder
            max_seq_length = max_seq_length,
            dtype = dtype,
            load_in_4bit = load_in_4bit,
        )
        
        # 2. Save ONLY the LoRA adapters (not merged)
        # This saves 'adapter_model.safetensors' and 'adapter_config.json'
        print(f"Saving LoRA adapters to {output_dir}...")
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        
        # Clear memory for next iteration
        del model, tokenizer
    else:
        print(f"Skipping {checkpoint_path} (Not found)")


print("Done. Now run the llama.cpp conversion script on this folder.")