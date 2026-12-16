import gc
import json
import math
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib.pyplot as plt
import pyarrow.parquet as pq
import torch
from datasets import Dataset as HFDataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          Trainer, TrainerCallback, TrainingArguments, set_seed)
from trl import SFTConfig, SFTTrainer

from src.corpus import CACHE, MODEL, RESULTS, REV, ROOT, SEED, SOURCE, save

DOMAIN = [
    "Does a federal extension to file also extend the time to pay tax?",
    "How does a day camp differ from an overnight camp for the dependent care credit?",
    "How do selling expenses affect the gain on the sale of a home?",
]
GENERAL = [
    "What is the capital city of France?",
    "At sea level, at what temperature in degrees Celsius does pure water boil?",
    "Which planet is known as the Red Planet?",
]
CPT = ROOT / "checkpoints" / "cpt"
CPT_EPOCHS = 1
CPT_LR = 1e-4
MAX_NEW_TOKENS = 160
ADAPTERS = {
    "A": {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "B": {"r": 16, "lora_alpha": 32, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                                                        "gate_proj", "up_proj", "down_proj"]},
}
SFT_EPOCHS = 4


class Windows(Dataset):
    def __init__(self, split):
        self.ids = pq.read_table(RESULTS / f"{split}.parquet")["input_ids"].to_pylist()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        t = torch.tensor(self.ids[idx], dtype=torch.long)
        return {"input_ids": t, "labels": t.clone()}


class LossLog(TrainerCallback):
    def __init__(self):
        self.points = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self.points.append([state.global_step, logs["loss"]])


def release():
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def generate(model, tok, questions):
    model.eval()
    answers = []
    for q in questions:
        ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                      return_tensors="pt").to(model.device)
        result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, temperature=1.0, top_p=1.0,
                                max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tok.eos_token_id, use_cache=True)
        answers.append(tok.decode(result[0, ids.shape[1]:], skip_special_tokens=True).strip())
    return answers


@torch.inference_mode()
def perplexity(model):
    model.eval()
    data = Windows("eval").ids
    tail = json.loads((RESULTS / "eval_tail.json").read_text())
    loss_sum = 0.0
    targets = 0
    for row in [*data, tail]:
        if len(row) < 2:
            continue
        x = torch.tensor([row], device=model.device)
        logits = model(input_ids=x, use_cache=False).logits
        for start in range(0, len(row) - 1, 128):
            end = min(start + 128, len(row) - 1)
            loss_sum += torch.nn.functional.cross_entropy(
                logits[0, start:end].float(), x[0, start + 1:end + 1], reduction="sum").item()
        targets += len(row) - 1
        del logits
    return {"targets": targets, "mean_nll": loss_sum / targets, "ppl": math.exp(loss_sum / targets)}


def start():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA GPU with native bfloat16 support (Ampere or newer).")
    set_seed(SEED)
    tok = AutoTokenizer.from_pretrained(SOURCE, revision=REV)
    model = AutoModelForCausalLM.from_pretrained(SOURCE, revision=REV, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    cfg = model.config
    head = model.get_output_embeddings().out_features
    assert head == cfg.vocab_size and len(tok) <= head
    architecture = {"base": MODEL, "revision": REV, "gpu": torch.cuda.get_device_name(),
                    "dtype": str(model.dtype), "layers": cfg.num_hidden_layers,
                    "heads": cfg.num_attention_heads, "kv_heads": cfg.num_key_value_heads,
                    "hidden": cfg.hidden_size, "head_dim": cfg.hidden_size // cfg.num_attention_heads,
                    "vocab": cfg.vocab_size, "lm_head": head,
                    "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    before = save("baseline.json", {"architecture": architecture, "domain": generate(model, tok, DOMAIN),
                                    "general": generate(model, tok, GENERAL), "eval": perplexity(model)})
    return model, tok, before


def train_cpt(model, tok):
    callback = LossLog()
    data = Windows("train")
    steps = CPT_EPOCHS * len(data)
    args = TrainingArguments(output_dir=str(CACHE / "trainer"), per_device_train_batch_size=1,
                             max_steps=steps, learning_rate=CPT_LR, warmup_steps=steps // 20,
                             lr_scheduler_type="cosine",
                             optim="adafactor", gradient_checkpointing=True,
                             gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1,
                             seed=SEED, data_seed=SEED, save_strategy="no", report_to="none",
                             dataloader_pin_memory=False, disable_tqdm=True, logging_nan_inf_filter=False)
    trainer = Trainer(model=model, args=args, train_dataset=data, callbacks=[callback])
    trainer.train()
    if len(callback.points) != args.max_steps or not all(math.isfinite(x[1]) for x in callback.points):
        raise RuntimeError("Incomplete or non-finite CPT loss history")
    model.save_pretrained(CPT)
    tok.save_pretrained(CPT)
    save("cpt_loss.json", callback.points)
    fig, ax = plt.subplots(figsize=(7, 3))
    steps_, losses = zip(*callback.points)
    ax.plot(steps_, losses, linewidth=0.8, alpha=0.35, color="#176b75", label="per step")
    k = 16
    smooth = [sum(losses[max(0, i - k + 1):i + 1]) / len(losses[max(0, i - k + 1):i + 1]) for i in range(len(losses))]
    ax.plot(steps_, smooth, linewidth=2, color="#c0392b", label=f"{k}-step moving mean")
    ax.legend()
    ax.set(xlabel="Optimizer step", ylabel="Next-token cross-entropy", title="Continual pre-training on tax publications")
    fig.tight_layout()
    fig.savefig(RESULTS / "cpt_loss.png", dpi=150)
    plt.close(fig)
    return callback.points


def evaluate_cpt(model, tok):
    return save("cpt_eval.json", {"domain": generate(model, tok, DOMAIN), "general": generate(model, tok, GENERAL),
                                  "eval": perplexity(model)})


def chat_split(split):
    pairs = [json.loads(s) for s in (ROOT / "data" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
    return HFDataset.from_list([{"prompt": [{"role": "user", "content": p["instruction"]}],
                                 "completion": [{"role": "assistant", "content": p["response"]}]} for p in pairs])


def quantized_cpt():
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.bfloat16)
    return AutoModelForCausalLM.from_pretrained(CPT, device_map={"": 0}, torch_dtype=torch.bfloat16,
                                               quantization_config=quant, attn_implementation="sdpa")


def adapter_control(model, tok):
    with model.disable_adapter():
        return save("adapter_off.json", {"domain": generate(model, tok, DOMAIN)})


def train_adapter(name, tok):
    set_seed(SEED)
    release()
    spec = ADAPTERS[name]
    base = prepare_model_for_kbit_training(quantized_cpt(), use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(**spec, task_type="CAUSAL_LM", lora_dropout=0.05, bias="none")
    args = SFTConfig(output_dir=str(CACHE / "sft"), per_device_train_batch_size=1, per_device_eval_batch_size=1,
                     gradient_accumulation_steps=4, num_train_epochs=SFT_EPOCHS, learning_rate=2e-4, bf16=True,
                     warmup_ratio=0.05, lr_scheduler_type="cosine",
                     max_length=256, completion_only_loss=True, logging_steps=1, save_strategy="no", report_to="none",
                     gradient_checkpointing_kwargs={"use_reentrant": False}, seed=SEED, data_seed=SEED,
                     disable_tqdm=True, dataset_num_proc=None, dataloader_pin_memory=False)
    trainer = SFTTrainer(model=base, args=args, processing_class=tok, train_dataset=chat_split("train"),
                         eval_dataset=chat_split("evaluation"), peft_config=config)
    pre = trainer.evaluate()["eval_loss"]
    trainer.train()
    post = trainer.evaluate()["eval_loss"]
    out = ROOT / "checkpoints" / f"adapter_{name}"
    trainer.model.peft_config["default"].base_model_name_or_path = CPT.relative_to(ROOT).as_posix()
    trainer.model.save_pretrained(out)
    (out / "README.md").unlink(missing_ok=True)
    loss = [[h["step"], h["loss"]] for h in trainer.state.log_history if "loss" in h]
    metrics = {"config": f"{name}: NF4, r={spec['r']}, alpha={spec['lora_alpha']}, {'/'.join(spec['target_modules'])}",
               "trainable": sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
               "steps": trainer.state.global_step, "epochs": SFT_EPOCHS,
               "eval_loss_before": pre, "eval_loss_after": post, "train_loss": loss}
    del trainer, base
    release()
    adapter = PeftModel.from_pretrained(quantized_cpt(), out)
    metrics["domain"] = generate(adapter, tok, DOMAIN)
    metrics["general"] = generate(adapter, tok, GENERAL)
    return adapter, metrics


def sft():
    tok = AutoTokenizer.from_pretrained(CPT)
    runs = {}
    for name in ADAPTERS:
        adapter, runs[name] = train_adapter(name, tok)
        if name == next(iter(ADAPTERS)):
            adapter_control(adapter, tok)
        del adapter
        release()
    best = min(runs, key=lambda n: runs[n]["eval_loss_after"])
    return save("sft.json", {**runs[best], "best": best, "adapters": runs})
