# %% [markdown]
# # LoRA Text Generation Fine-tuning
# 
# In this notebook, we'll fine-tune the `ibm-granite/granite-3.1-8b-instruct` text generation model using LoRA and a custom dataset built from `social_media_user_behavior.csv`.
# 
# The goal is to turn structured social media user behavior data into a prompt-completion dataset, then fine-tune a generative model to produce user behavior summaries.
# 
# LoRA allows us to train a small adapter instead of updating the full model weights, making fine-tuning much more efficient for large language models.

# %%
# !pip install --quiet transformers accelerate evaluate datasets peft bitsandbytes

# %% [markdown]
# We are going to use the `ibm-granite/granite-3.1-8b-instruct` text generation model and fine-tune it on user behavior summaries derived from the CSV dataset.
# 
# This model can be adapted with LoRA for efficient generative fine-tuning on structured prompt-completion examples.

# %%
model_checkpoint = "ibm-granite/granite-3.1-8b-instruct"

# %% [markdown]
# ## Preparing the Social Media Behavior Dataset
# 
# We'll build a text generation dataset from `social_media_user_behavior.csv` by turning structured user behavior rows into prompt-completion pairs.

# %%
import os
import pandas as pd
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling, BitsAndBytesConfig
from peft import PeftModel, LoraConfig, get_peft_model

# Set environment variable to help with CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def print_model_size(path):
    size = 0
    for f in os.scandir(path):
        size += os.path.getsize(f)

    print(f"Model size: {(size / 1e6):.2f} MB")


def print_trainable_parameters(model, label):
    parameters, trainable = 0, 0
    for _, p in model.named_parameters():
        parameters += p.numel()
        trainable += p.numel() if p.requires_grad else 0

    print(f"{label} trainable parameters: {trainable:,}/{parameters:,} ({100 * trainable / parameters:.2f}%)")


file_path = "social_media_user_behavior.csv"
df = pd.read_csv(file_path)
print("Dataset shape:", df.shape)
display(df.head())

# %% [markdown]
# ### Create Prompt-Completion Pairs
# 
# We generate text examples from each row, using the structured features to create a natural language prompt and a summary response.

# %%
def build_text_example(row):
    system_prompt = "Predict the user's mood while scrolling on social media and whether they would be likely to take social media breaks or not based on the information provided in the user prompt.\n\n"
    user_prompt = (
        f"Age: {row['age']}\n"
        f"Gender: {row['gender']}\n"
        f"Platform: {row['primary_platform']}\n"
        f"Daily usage: {row['daily_usage_hours']}\n"
        f"Purpose: {row['primary_purpose']}\n"
        f"Mental health score: {row['self_reported_mental_health_score']}\n\n"
    )

    mood = row["mood_while_scrolling"].lower()
    social_media_breaks = row["takes_social_media_breaks"].lower()

    if social_media_breaks == "yes":
        social_media_breaks = "most likely"
    else:
        social_media_breaks = "most likely not"
    final_composed_response = f"They are likely to be in a {mood} mood and would {social_media_breaks} take social media breaks during their day to day life."
    message = list([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": final_composed_response}
    ])
    return message

text_df = df.copy()
text_df['text'] = text_df.apply(build_text_example, axis=1)

# Build a text-only dataset for generation fine-tuning
raw_dataset = Dataset.from_pandas(text_df[['text']])
raw_dataset = raw_dataset.train_test_split(test_size=0.1, seed=42)

# %%
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Current CUDA device:", torch.cuda.current_device())
    print("CUDA device name:", torch.cuda.get_device_name(0))

# %% [markdown]
# ### Tokenization and Dataset Preparation
# 
# Tokenize the prompt-completion examples for causal language model fine-tuning.

# %%
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, trust_remote_code=True, use_fast=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

max_length = 256  # Reduced from 512 to save memory

def tokenize_examples(examples):
    texts = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        for messages in examples["text"]
    ]

    tokenized = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length
    )

    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_datasets = raw_dataset.map(tokenize_examples, batched=True, remove_columns=["text"])

# %% [markdown]
# ## Fine-Tuning with LoRA
# 
# We will fine-tune only the adapter layers using LoRA while keeping the base Granite model frozen.

# %%
def build_lora_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_checkpoint,
        trust_remote_code=True,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )

    lora_config = LoraConfig(
        r=4,  # Reduced from 16 to save memory
        lora_alpha=16,
        target_modules=["q_proj", "k_proj"],
        lora_dropout=0.1,
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.gradient_checkpointing_enable()  # Enable gradient checkpointing to save memory
    model.to(device)
    print_trainable_parameters(model, label="LoRA")
    return model

# %% [markdown]
# ### Train the LoRA Adapter

# %%
training_arguments = TrainingArguments(
    output_dir="./granite-lora",
    per_device_train_batch_size=4,  # Small batch size for memory
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,
    num_train_epochs=5,
    learning_rate=2e-4,
    fp16=True,
    save_total_limit=1,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# %%
trainer = Trainer(
    model=build_lora_model(),
    args=training_arguments,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    data_collator=data_collator,
)

train_results = trainer.train()
print(train_results)

trainer.save_model("./granite-lora")
print_model_size("./granite-lora")

# %% [markdown]
# ## Running Inference
# 
# Load the LoRA adapter on top of the base Granite model and generate summaries from new prompts.

# %%
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Inference device:", device)

base_model = AutoModelForCausalLM.from_pretrained(
    model_checkpoint,
    trust_remote_code=True,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    ),
    device_map="auto",
    torch_dtype=torch.float16,
)

inference_model = PeftModel.from_pretrained(base_model, "./granite-lora")

# %%
def generate_text(prompt, model, tokenizer):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]
    messages = [
        {"role": "system", "content": "Predict the user's mood while scrolling on social media and whether they would be likely to take social media breaks or not based on the information provided in the user prompt.\n\n"},
        {"role": "user", "content": prompt},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=True,
            temperature=0.1,
            top_p=0.9,
            repetition_penalty=5.0,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][input_len:], skip_special_tokens=True)

# %% [markdown]
# ### Compare Base Model vs. Fine-Tuned LoRA Model
# 
# Run a representative prompt through the pretrained Granite base model and through the LoRA-fine-tuned model to compare outputs.

# %%
representative_prompt = (
    "Age: 28\n"
    "Gender: Female\n"
    "Primary platform: Instagram\n"
    "Daily usage hours: 3.5\n"
    "Purpose: Entertainment\n"
    "Mental health score: 2\n"
)

tokenizer = tokenizer = AutoTokenizer.from_pretrained("./granite-lora")

print("REPRESENTATIVE PROMPT:\n", representative_prompt)
print("\n--- Base model reasoning output (no fine-tuning) ---\n")
print(generate_text(representative_prompt, base_model, tokenizer))
print("\n--- Fine-tuned LoRA reasoning output ---\n")
print(generate_text(representative_prompt, inference_model, tokenizer))

# %% [markdown]
# ## Results:
# - For an 8B parameter model in FP16/BF16, training requires:
#     - Weights
#         - 8B params × 2 bytes ≈ 16 GB
#     - Gradients
#         - ≈ 16 GB
#     - Optimizer states (AdamW is standard)
#         - First moment (m) ≈ 16 GB
#         - Second moment (v) ≈ 16 GB
#     - Activations (depends on seq length, batch size)
#         - typically 8–20+ GB
# 
# - Total memory requirement
#     - ~70–90 GB VRAM
# 
# #### The results demonstrate that while full fine-tuning of an 8B parameter model requires prohibitive GPU memory (70–90 GB range), parameter-efficient fine-tuning techniques such as QLoRA reduce memory requirements by over an order of magnitude, enabling practical adaptation of large language models on single consumer GPUs. 
# 
# ### This significantly lowers the barrier to entry for fine-tuning large-scale models, enabling rapid iteration and experimentation in resource-constrained environments without requiring distributed training infrastructure.


