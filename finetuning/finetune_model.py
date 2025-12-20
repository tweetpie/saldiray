import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, SFTConfig
import pandas as pd
from datasets import DatasetDict, Dataset
from sklearn.model_selection import train_test_split

import time

start = time.time()

batch_size = 2
num_of_epochs = 1

model_id = "Qwen/Qwen2.5-Coder-7B-Instruct"
model_name = model_id.split("/")[-1]
cache_dir = './.cache'

root_dir = "./finetuning-qwen2.5-7b"

tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir)
tokenizer.padding_side = 'right'  # to prevent warnings
tokenizer.pad_token = tokenizer.eos_token

system_prompt_eng = """
You are an assistant that formalize the short text messages. You will make
given text messages like tweets, chat messages, or other short text messages
which contains grammar mistakes, typos, slang, and other informal language
into a formal text message. While doing this:
1) Try to find homophones based on the context and try to convert it to correct word.
2) Try to find slang and based on the context convert them to a formal word.
3) Try to fix the spelling mistakes
Important:
1) Do not change the structure of the sentence.
2) Do not add extra words into the sentence.
3) Do not remove any word from the sentence.
"""

def create_conversation(sample):
    return {
        "messages": [
            {"role": "system", "content": system_prompt_eng},
            {"role": "user", "content": sample["broken_string"]},
            {"role": "assistant", "content": sample["original"]}
        ]
    }

train_df = pd.read_csv(
    f"{root_dir}/wikipedia_training_dataset_900K_with_profanity.csv", encoding="utf-8")

train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

# create train and validation splits
train_df, test_df = train_test_split(train_df, test_size=0.1, random_state=42)
train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=42)

dataset = DatasetDict({
    "train": Dataset.from_pandas(train_df),
    "validation": Dataset.from_pandas(val_df),
    "test": Dataset.from_pandas(test_df),
})


dataset = dataset.map(create_conversation, batched=False, num_proc=1)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
)

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    attn_implementation="flash_attention_2",
    quantization_config=bnb_config,
)
model.config.use_cache = False
# model.to("cuda:2")

# LoRA config based on QLoRA paper & Sebastian Raschka experiment
peft_config = LoraConfig(
    lora_alpha=8,
    lora_dropout=0.05,
    r=8,
    bias="none",
    target_modules=[
        "q_proj",
        "up_proj",
        "o_proj",
        "k_proj",
        "down_proj",
        "gate_proj",
        "v_proj",
    ],
    task_type="CAUSAL_LM",
)


model = prepare_model_for_kbit_training(model)
# add LoRA adaptor
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

max_seq_length = 4096  # max sequence length for model and packing of the dataset

run_id = "900K_profanity"
train_args = SFTConfig(
    output_dir=f"{root_dir}/model_output/run_{run_id}/",  # Use unique path per run
    run_name=model_name,                                  # Helpful for logging tools like wandb
    seed=42,

    # Training duration
    num_train_epochs=1.0,                                 # At least 1 epoch
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,

    # Optimizer and scheduler
    optim="adamw_torch_fused",
    learning_rate=1e-5,                                   # More stable for small dataset
    weight_decay=0.01,
    lr_scheduler_type="linear",
    warmup_ratio=0.03,                                    # 3% warmup steps

    # Precision
    bf16=True,
    fp16=False,

    # Logging
    logging_steps=15000,                                     # Log every 20 steps

    # Evaluation and checkpoint saving (25% of steps per epoch)
    eval_strategy="steps",
    save_strategy="steps",
    save_steps=30000,                                      # Adjust based on your step count (~20k per epoch)
    eval_steps=30000,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    # Sequence handling
    max_seq_length=max_seq_length,                        # Define according to tokenizer/model
    push_to_hub=False                                     # Set True if you're using HuggingFace Hub
)

trainer = SFTTrainer(
    model=model,
    args=train_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    processing_class=tokenizer,
)

print("Finetuning for model:", model_id)
trainer.train()
trainer.save_model()

end = time.time()

print(start)
print(end)
print("ELAPSED TIME:", end-start)
