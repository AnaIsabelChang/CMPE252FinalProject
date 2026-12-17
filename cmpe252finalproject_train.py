import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time
import gc
import json
import matplotlib.pyplot as plt

import torch
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, BitsAndBytesConfig
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 1. Set persistent project directory on RunPod
PROJECT_DIR = "/workspace/cmpe252FinalProject"
os.makedirs(PROJECT_DIR, exist_ok=True)

# 2. Login to Hugging Face to access the Meta/Llama3-8B LLM
os.environ.get("HF_TOKEN")

# ---------------------------------------------------------
# PREPROCESSING: DATA FORMATTING (EMBEDDINGS) AND TOKENIZATION
# ---------------------------------------------------------

MODEL_ID = "meta-llama/Meta-Llama-3-8B"
DATASET_ID = "sahil2801/CodeAlpaca-20k"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
# Differnt lengths batches padded to a uniform length
tokenizer.pad_token = tokenizer.eos_token  



def preprocess_function(examples):
    prompts = []
    for inst, inp, out in zip(examples['instruction'], examples['input'], examples['output']):
        if inp.strip():  # strips empty lines
            text = f"Instruction:\n{inst}\n\nInput:\n{inp}\n\nResponse:\n{out}"
        else:
            text = f"Instruction:\n{inst}\n\nResponse:\n{out}"
        prompts.append(text)
    # Each example line trucated to 1024 tokens and omit OOM during GPU training.
    inputs = tokenizer(prompts, truncation=True, max_length=1024, padding="max_length") 
    # Mask padding tokens with -100 so PyTorch Cross Entropy loss isn't calculated on padding
    labels = []
    for input_ids, attention_mask in zip(inputs["input_ids"], inputs["attention_mask"]):
        labels.append([tok if mask == 1 else -100 for tok, mask in zip(input_ids, attention_mask)])
    inputs["labels"] = labels
    return inputs

dataset = load_dataset(DATASET_ID, split="train")
# Applies the above tokenization and formatting to complete dataset
tokenized_dataset = dataset.map(preprocess_function, batched=True, remove_columns=dataset.column_names)
# Splits dataset 95% training and 5% validtion.
split_dataset = tokenized_dataset.train_test_split(test_size=0.05, seed=42)


# ---------------------------------------------------------
# CORE EXPERIMENT RUNNER: SAVE ADAPTERS AND METRICS
# ---------------------------------------------------------

def run_experiment(config_name, peft_config, quantization_config=None):
    print("\n" + "#"*60)
    print(f" STARTING EXPERIMENT: {config_name}")
    print("#"*60)
    
    # 1. Flush VRAM and reset peak memory counter
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Creates dedicated directory inside Ro
    run_dir = os.path.join(PROJECT_DIR, config_name) 
    os.makedirs(run_dir, exist_ok=True)
    
    # 2. Load Base Model (llama-3-8B as bfloat16) onto GPU clusters.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    # Applies to QLoRA only (freezes the quantized base weights, 
    # casts layer norms to higher precision for stability, and
    # enables gradient checkpointing to save memory.)
    if quantization_config is not None:
        model = prepare_model_for_kbit_training(model)
    # Freezes the base Llama-3 weights and injects the trainable
    # low-rank adapters (LoRA, QLoRA, or DoRA, one at a time). 
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    
    # 3. Training Arguments (Optimized for A100)
    training_args = TrainingArguments(
        output_dir=os.path.join(run_dir, "checkpoints"),
        # Effective Batch Size = 16 (4x4)
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        # Minimum number of epochs to train QLoRA
        num_train_epochs=1,
        # Based on QLoRA suggested Learning Rate
        learning_rate=2e-4,
        # Enable NVIDIA A100 GPUs Tensor Core optimization
        bf16=True,
        tf32=True,
        # Evaluates validation loss on the 1,000 example test
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        report_to="none"
    )

    # Trainer configuration includes: Cross-Entropy loss function, 
    # AdamW optimizer, Learning Rate with linear decay, and Linear Schduler.
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=split_dataset["train"],
        eval_dataset=split_dataset["test"]
    )
    
    start_time = time.time()
    train_result = trainer.train()
    total_time = time.time() - start_time
    peak_mem_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    final_loss = round(train_result.training_loss, 4)
    
    # 4. Save final adapters & metrics JSON before cleanup
    final_adapter_dir = os.path.join(run_dir, "final_adapter")
    trainer.model.save_pretrained(final_adapter_dir)
    tokenizer.save_pretrained(final_adapter_dir)
    
    summary = {
        "method": config_name,
        "time_sec": round(total_time, 2),
        "peak_vram_gb": peak_mem_gb,
        "final_loss": final_loss,
        "log_history": trainer.state.log_history
    }
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nDONE {config_name} | Time: {total_time:.2f}s | Peak VRAM: {peak_mem_gb} GB | Loss: {final_loss}")
    
    # 5. Cleanup memory before next model
    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    
    return summary



# ---------------------------------------------------------
# RUN LoRA, DoRA, and QLoRA + PRINT SUMMARY TABLE
# ---------------------------------------------------------

# Adapt the three Attention adapters, and MLP/FeedForward Model linear projections for higher 
# accury on reasoning and HumanEval coding benchmar. 
TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

lora_config = LoraConfig(r=16, lora_alpha=32, target_modules=TARGET_MODULES, task_type="CAUSAL_LM")
dora_config = LoraConfig(r=16, lora_alpha=32, target_modules=TARGET_MODULES, use_dora=True, task_type="CAUSAL_LM")
qlora_config = LoraConfig(r=16, lora_alpha=32, target_modules=TARGET_MODULES, task_type="CAUSAL_LM")

# Configure 4-bit quantization to transform Standar LoRA into QLoRA.
bnb_4bit_config = BitsAndBytesConfig(
    # Freeze 8 billion each base model weights from 16-bit to 4-bit
    load_in_4bit=True,
    # Converts from 4-bit to NF4
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

results = {}
results["LoRA"]  = run_experiment("lora", lora_config)
results["DoRA"]  = run_experiment("dora", dora_config)
results["QLoRA"] = run_experiment("qlora", qlora_config, quantization_config=bnb_4bit_config)

print("\n" + "="*65)
print(f"{'Method':<10} | {'Time (s)':<12} | {'Peak VRAM (GB)':<15} | {'Final Loss':<10}")
print("-"*65)
for method, m in results.items():
    print(f"{method:<10} | {m['time_sec']:<12} | {m['peak_vram_gb']:<15} | {m['final_loss']:<10}")
print("="*65)


# ---------------------------------------------------------
# GENERATE COMPARISON PLOTS
# ---------------------------------------------------------
methods = ["lora", "dora", "qlora"]
labels = ["LoRA", "DoRA", "QLoRA"]
colors = ["#2563eb", "#16a34a", "#dc2626"]  # Blue, Green, Red

data = {}
for m in methods:
    path = os.path.join(PROJECT_DIR, m, "metrics.json")
    with open(path, "r") as f:
        data[m] = json.load(f)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("LoRA vs. DoRA vs. QLoRA on Alpaca-Cleaned (Llama-3-8B)", fontsize=15, fontweight="bold")

# PLOT 1: Training Loss Curve
ax1 = axes[0, 0]
for m, label, color in zip(methods, labels, colors):
    train_logs = [x for x in data[m]["log_history"] if "loss" in x]
    steps = [x["step"] for x in train_logs]
    losses = [x["loss"] for x in train_logs]
    ax1.plot(steps, losses, label=label, color=color, linewidth=1.8, alpha=0.85)

ax1.set_title("Training Loss Convergence", fontweight="bold")
ax1.set_xlabel("Training Step")
ax1.set_ylabel("Training Loss")
ax1.legend()
ax1.grid(True, linestyle="--", alpha=0.5)

# PLOT 2: Validation Loss Curve
ax2 = axes[0, 1]
for m, label, color in zip(methods, labels, colors):
    eval_logs = [x for x in data[m]["log_history"] if "eval_loss" in x]
    steps = [x["step"] for x in eval_logs]
    eval_losses = [x["eval_loss"] for x in eval_logs]
    ax2.plot(steps, eval_losses, marker="o", label=label, color=color, linewidth=2)

ax2.set_title("Validation Loss (5% Held-Out Split)", fontweight="bold")
ax2.set_xlabel("Training Step")
ax2.set_ylabel("Validation Loss")
ax2.legend()
ax2.grid(True, linestyle="--", alpha=0.5)

# PLOT 3: Peak VRAM Usage (GB)
ax3 = axes[1, 0]
vram_values = [data[m]["peak_vram_gb"] for m in methods]
bars3 = ax3.bar(labels, vram_values, color=colors, width=0.5, edgecolor="black")
ax3.set_title("Peak GPU Memory Allocated (GB)", fontweight="bold")
ax3.set_ylabel("Peak VRAM (GB)")
ax3.set_ylim(0, max(vram_values) * 1.2)
ax3.grid(axis="y", linestyle="--", alpha=0.5)

for bar in bars3:
    yval = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, yval + 0.3, f"{yval:.2f} GB", ha="center", fontweight="bold")

# PLOT 4: Total Training Time (Minutes)
ax4 = axes[1, 1]
time_mins = [data[m]["time_sec"] / 60.0 for m in methods]
bars4 = ax4.bar(labels, time_mins, color=colors, width=0.5, edgecolor="black")
ax4.set_title("Total Training Time (1 Epoch)", fontweight="bold")
ax4.set_ylabel("Time (Minutes)")
ax4.set_ylim(0, max(time_mins) * 1.2)
ax4.grid(axis="y", linestyle="--", alpha=0.5)

for bar in bars4:
    yval = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2, yval + 0.3, f"{yval:.1f} min", ha="center", fontweight="bold")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
save_path = os.path.join(PROJECT_DIR, "peft_comparison_plots.png")
plt.savefig(save_path, dpi=300)
print(f"Saved high-res figure to: {save_path}")
