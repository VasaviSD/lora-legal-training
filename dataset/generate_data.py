import json
import re
import os
from tqdm import tqdm
from mlx_lm import load, generate
# from datasets import load_dataset # If using HF datasets

# ==========================================
# 1. CONFIGURATION
# ==========================================
MODEL_PATH = "mlx-community/Llama-3.2-3B-Instruct-4bit"
OUTPUT_FILE = "data/legal_data.jsonl"

# ==========================================
# 1. LOAD YOUR DATA (JSONL FIX)
# ==========================================
DATA_FILE_PATH = "data/train.jsonl"
source_dataset = []

print(f"Loading data from {DATA_FILE_PATH}...")

with open(DATA_FILE_PATH, "r", encoding="utf-8") as f:
    for line_number, line in enumerate(f):
        # Skip empty lines to prevent errors
        if line.strip(): 
            try:
                data = json.loads(line)
                source_dataset.append(data)
            except json.JSONDecodeError as e:
                print(f"Skipping line {line_number} due to bad formatting: {e}")

print(f"Successfully loaded {len(source_dataset)} records.")

# ==========================================
# 2. LOAD MODEL
# ==========================================
print(f"Loading {MODEL_PATH} into Unified Memory...")
model, tokenizer = load(MODEL_PATH)

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def create_prompt(text_chunk):
    system_prompt = """You are a data generator for a legal AI. 
    Your goal is to create high-quality training data based strictly on the provided text.
    Do not use outside knowledge. If the text does not mention a penalty/rule, do not invent one."""

    user_prompt = f"""
    ### INSTRUCTIONS:
    Read the Law Section below. Then, generate a JSON object containing:
    1. A hypothetical legal scenario/question based on the text.
    2. A step-by-step reasoning chain (Issue, Rule, Application, Conclusion).
    3. The final answer.

    ### EXAMPLE INPUT:
    Law Section: "The term 'domestic animal' includes dogs, cats, and farm livestock. It does not include wild animals kept as pets."

    ### EXAMPLE OUTPUT:
    {{
        "question": "My neighbor keeps a pet tiger in his backyard. Is this considered a 'domestic animal' under the law?",
        "reasoning": "1. Issue: We must determine if a pet tiger fits the definition of 'domestic animal'. 2. Rule: The text explicitly includes dogs, cats, and livestock, but excludes 'wild animals kept as pets'. 3. Application: A tiger is a wild animal. Even though it is kept as a pet in a backyard, the exclusion applies. 4. Conclusion: The tiger is not a domestic animal.",
        "answer": "No, a pet tiger is not considered a 'domestic animal'. The law explicitly excludes wild animals kept as pets, regardless of their living situation."
    }}

    ### YOUR TURN:
    
    Law Section:
    "{text_chunk[:1500]}"

    Generate the JSON response below:
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]
    
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

# ==========================================
# 4. RUNNING GENERATION (STREAMING SAVE)
# ==========================================

# Check if output file exists to avoid overwriting (optional)
if os.path.exists(OUTPUT_FILE):
    print(f"Warning: Appending to existing file {OUTPUT_FILE}")

source_dataset = source_dataset[1410:]

# Open the file in APPEND mode ('a') so we save every single line as it finishes
with open(OUTPUT_FILE, "a", encoding="utf-8") as f_out:
    
    # Iterate through your real dataset
    # We use enumerate just in case you want to restart from a specific index later
    for i, record in enumerate(tqdm(source_dataset)):
        
        # 1. Get the text
        # Adjust 'document' to match your actual column name (e.g., 'text', 'content')
        text_chunk = record.get('document', '') 
        
        # Skip if too short
        if len(text_chunk) < 100: 
            continue

        # 2. Create Prompt
        prompt = create_prompt(text_chunk)
        
        # 3. Generate
        # I added max_tokens back (it's safe) to prevent infinite loops
        try:
            response_text = generate(
                model, 
                tokenizer, 
                prompt=prompt, 
                max_tokens=600, 
                verbose=False
            )
        except Exception as e:
            print(f"Generation failed for item {i}: {e}")
            continue
        
        # 4. Parse JSON
        try:
            # Find the JSON object in the response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                qa_pair = json.loads(json_match.group(0))
                
                # Create the final training entry
                entry = {
                    "original_text": text_chunk,
                    "question": qa_pair.get("question"),
                    "chain_of_thought": qa_pair.get("reasoning"),
                    "answer": qa_pair.get("answer")
                }
                
                # 5. WRITE IMMEDIATELY TO FILE
                # json.dumps converts the dict to a string, we add a newline
                f_out.write(json.dumps(entry) + "\n")
                
                # Optional: Force write to disk immediately (good for debugging)
                f_out.flush() 
                
        except json.JSONDecodeError:
            # The model failed to produce valid JSON. This is normal.
            # We just skip this one.
            pass
        except Exception as e:
            print(f"Error processing item {i}: {e}")
print(f"\nDone! Data saved to {OUTPUT_FILE}")
