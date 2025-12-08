from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
import torch

# --- Configuration ---
import os
# Get the directory of this script and resolve paths relative to repo root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
INPUT_FILE = os.path.join(REPO_ROOT, "data", "legal_data.jsonl")
max_seq_length = 4096 
dtype = torch.bfloat16 
load_in_4bit = False   

# 1. Load Model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "Qwen/Qwen2.5-7B-Instruct", 
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

# 2. Add LoRA
model = FastLanguageModel.get_peft_model(
    model,
    r = 32, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0, 
    bias = "none", 
    use_gradient_checkpointing = "unsloth", 
    random_state = 3407,
    use_rslora = False,  
    loftq_config = None, 
)

# 3. Load Dataset
dataset = load_dataset("json", data_files=INPUT_FILE, split="train")

# 4. Formatting Prompt
alpaca_prompt = """You are an expert legal assistant. A user will ask you a question about their legal situation. Provide a helpful, general-purpose answer. Do not provide definitive legal advice.

### Instruction:
Analyze the provided legal context and answer the question based on the reasoning.

### Input:
{}

### Response:
{}"""

EOS_TOKEN = tokenizer.eos_token 

def formatting_prompts_func(examples):
    questions = examples["question"]
    contexts  = examples["original_text"]
    reasonings = examples["chain_of_thought"]
    answers   = examples["answer"]
    texts = []
    for question, context, reasoning, answer in zip(questions, contexts, reasonings, answers):
        full_input = f"{question}\n\nContext:\n{context}"
        full_output = f"Reasoning:\n{reasoning}\n\nAnswer:\n{answer}"
        text = alpaca_prompt.format(full_input, full_output) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }

dataset = dataset.map(formatting_prompts_func, batched = True)

# --- STAGE CALCULATIONS ---
# We assume batch_size=2 and grad_accum=4 (Total = 8)
# The final 25k will happen automatically at the end of the epoch

# 5. Trainer
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False, 
    args = TrainingArguments(
        per_device_train_batch_size = 2, 
        gradient_accumulation_steps = 4,
        warmup_steps = 10,
        num_train_epochs = 1, # We only need 1 pass over the 25k data
        
        # --- CHECKPOINTING STRATEGY ---
        save_strategy = "steps",
        save_steps = 625, # Save every 625 steps (approx every 5k rows)
        save_total_limit = 5, # Keep the last 5 checkpoints (don't delete them)
        output_dir = os.path.join(REPO_ROOT, "checkpoints"), # Checkpoints will be saved here
        # -----------------------------

        learning_rate = 2e-4,
        fp16 = False,
        bf16 = True, 
        logging_steps = 1,
        optim = "adamw_8bit", 
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
    ),
)

# 6. Train
print("Starting training... Checkpoints will be saved at 5k, 10k, 15k intervals.")
trainer_stats = trainer.train()


print("Training finished. Now converting stages to GGUF...")
