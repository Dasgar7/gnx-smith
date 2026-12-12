import os, json, time, urllib.request
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, TrainerCallback
from peft import LoraConfig, get_peft_model

TOPIC = "gnxsmith-7f3c9a"
BASE = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = "/content/gnx-smith-1.0"

def note(msg):
    print(msg, flush=True)
    try:
        urllib.request.urlopen(urllib.request.Request(
            "https://ntfy.sh/" + TOPIC, data=msg.encode()[:3000],
            headers={"Title": "GNX Smith"}), timeout=10)
    except Exception:
        pass

note("start on " + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU"))

raw = load_dataset("databricks/databricks-dolly-15k", split="train")
raw = raw.filter(lambda r: r["context"].strip() == "" and len(r["instruction"]) < 400)
raw = raw.select(range(min(4000, len(raw))))
note("rows " + str(len(raw)))

SYS = "You are GNX Smith, a fast assistant made by Genex. Answer short and clear. No filler."
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

def fmt(r):
    text = ("<|im_start|>system\n" + SYS + "<|im_end|>\n<|im_start|>user\n" + r["instruction"] +
            "<|im_end|>\n<|im_start|>assistant\n" + r["response"] + "<|im_end|>")
    enc = tok(text, truncation=True, max_length=512)
    enc["labels"] = list(enc["input_ids"])
    return enc

ds = raw.map(fmt, remove_columns=raw.column_names, load_from_cache_file=False)
note("tokenized " + str(len(ds)))

note("loading model")
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float16)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    task_type="CAUSAL_LM", target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
note("model ready")

def collate(batch):
    n = max(len(b["input_ids"]) for b in batch)
    ids, lab, att = [], [], []
    for b in batch:
        pad = n - len(b["input_ids"])
        ids.append(b["input_ids"] + [tok.pad_token_id] * pad)
        lab.append(b["labels"] + [-100] * pad)
        att.append([1] * len(b["input_ids"]) + [0] * pad)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}

steps = 0
class Log(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        global steps
        if logs and state.global_step != steps:
            steps = state.global_step
            note("step %d loss %s" % (state.global_step, logs.get("loss")))

tr = Trainer(model=model, args=TrainingArguments(
    output_dir="/content/ckpt", per_device_train_batch_size=4, gradient_accumulation_steps=4,
    num_train_epochs=1, learning_rate=2e-4, logging_steps=25, save_strategy="no",
    fp16=True, report_to=[], disable_tqdm=True), train_dataset=ds, data_collator=collate,
    callbacks=[Log()])
note("training start")
tr.train()
note("training done")

merged = model.merge_and_unload()
merged.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)
note("saved to " + OUT)

merged.eval()
prompt = "<|im_start|>system\n" + SYS + "<|im_end|>\n<|im_start|>user\nHi, who are you?<|im_end|>\n<|im_start|>assistant\n"
inp = tok(prompt, return_tensors="pt").to(merged.device)
with torch.no_grad():
    out = merged.generate(**inp, max_new_tokens=60, do_sample=False)
ans = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
note("ANSWER: " + ans.strip()[:500])
