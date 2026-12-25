#!/usr/bin/env python3
"""Stage-1: Coconut-style latent SFT for Qwen3.5-9B on RAVEN.

Two sub-phases folded into one curriculum trainer:
  (a) Perception-grounded warmup: train on perception_sft (image -> metadata + answer),
      teaching the model to emit accurate percepts. No latent tokens yet.
  (b) Coconut curriculum: on latent_sft, progressively replace the first `k` textual
      reasoning steps with `latent_per_step` <|latent|> slots. Epoch schedule advances k.

Loss is next-token CE on the response tokens only (prompt + image tokens are masked to
-100). Latent slots carry no label (their "output" is a continuous thought, not a token).

Run (single node, torchrun over the free L40S GPUs):
  torchrun --nproc_per_node=8 train_sft_coconut.py --config sft_config.yaml
This is a from-scratch HF training loop (NOT verl) because Coconut needs a custom forward;
Stage-2 RL uses verl. Kept deliberately small & readable for smoke-testing.
"""
import argparse, json, os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoProcessor, AutoModelForImageTextToText, get_cosine_schedule_with_warmup
from PIL import Image
import yaml

from coconut_qwen import CoconutQwen, add_latent_tokens, LATENT_TOKEN


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


class RavenLatentDataset(Dataset):
    """Builds Coconut curriculum samples. `stage` controls how many CoT steps -> latent."""
    def __init__(self, records, processor, latent_per_step=2, stage=0, mode="latent"):
        self.recs = records
        self.proc = processor
        self.latent_per_step = latent_per_step
        self.stage = stage
        self.mode = mode  # "perception" or "latent"

    def __len__(self):
        return len(self.recs)

    def _build_text(self, r):
        """Return (prompt_text, target_text) with latent markers per curriculum stage."""
        if self.mode == "perception":
            return r["prompt"], r["response"]
        # latent mode: split CoT into sentence-ish steps, replace first `stage` with latents
        steps = [s.strip() for s in r["cot"].split(". ") if s.strip()]
        kept, latent_block = [], ""
        for i, s in enumerate(steps):
            if i < self.stage:
                latent_block += LATENT_TOKEN * self.latent_per_step
            else:
                kept.append(s)
        remaining_cot = (". ".join(kept) + ". ") if kept else ""
        target = f"{latent_block}{remaining_cot}{r['answer']}"
        return r["prompt"], target

    def __getitem__(self, i):
        r = self.recs[i]
        prompt_text, target_text = self._build_text(r)
        # Base (non-instruct) Qwen3.5 has no usable chat template, so we build the prompt
        # manually. Each image is a <|vision_start|><|image_pad|><|vision_end|> placeholder
        # that the processor expands to the right number of vision patches.
        imgs = [Image.open(p).convert("RGB") for p in r["images"]]
        IMG = "<|vision_start|><|image_pad|><|vision_end|>"
        prompt = f"{IMG}{IMG}\n{prompt_text}\n"
        full_text = prompt + target_text
        enc = self.proc(text=[full_text], images=imgs, return_tensors="pt", padding=False)
        prompt_only = self.proc(text=[prompt], images=imgs, return_tensors="pt", padding=False)
        input_ids = enc["input_ids"][0]
        labels = input_ids.clone()
        # mask everything up to the end of the prompt (image + prompt tokens)
        plen = prompt_only["input_ids"].shape[1]
        labels[:plen] = -100
        # latent slots carry no supervision
        latent_id = self.proc.tokenizer.convert_tokens_to_ids(LATENT_TOKEN)
        labels[input_ids == latent_id] = -100
        item = {"input_ids": input_ids, "labels": labels,
                "attention_mask": enc["attention_mask"][0]}
        for k in ("pixel_values", "image_grid_thw"):
            if k in enc:
                item[k] = enc[k]
        return item


def collate(batch, pad_id):
    maxlen = max(x["input_ids"].size(0) for x in batch)
    def pad(t, val):
        return torch.cat([t, t.new_full((maxlen - t.size(0),), val)]) if t.size(0) < maxlen else t
    input_ids = torch.stack([pad(x["input_ids"], pad_id) for x in batch])
    labels = torch.stack([pad(x["labels"], -100) for x in batch])
    attn = torch.stack([pad(x["attention_mask"], 0) for x in batch])
    out = {"input_ids": input_ids, "labels": labels, "attention_mask": attn}
    # concat vision tensors along batch/patch dim (Qwen packs patches)
    if "pixel_values" in batch[0]:
        out["pixel_values"] = torch.cat([x["pixel_values"] for x in batch], dim=0)
        out["image_grid_thw"] = torch.cat([x["image_grid_thw"] for x in batch], dim=0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny run: few samples, 1 step/stage")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world > 1:
        torch.distributed.init_process_group("nccl")
        torch.cuda.set_device(local_rank)

    processor = AutoProcessor.from_pretrained(cfg["model_path"], trust_remote_code=False)
    # Single-process: shard the 9B model across all visible GPUs (device_map="auto") — a
    # single L40S (46GB) cannot hold 9B weights + the Coconut multi-forward activation
    # graph. Multi-process (torchrun) training should wrap with FSDP instead.
    load_kwargs = dict(dtype=torch.bfloat16, trust_remote_code=False,
                       attn_implementation=cfg.get("attn_impl", "eager"))
    if world > 1:
        base = AutoModelForImageTextToText.from_pretrained(cfg["model_path"], **load_kwargs)
        base = base.to(f"cuda:{local_rank}")
    else:
        base = AutoModelForImageTextToText.from_pretrained(
            cfg["model_path"], device_map="auto", **load_kwargs)
    ids = add_latent_tokens(processor.tokenizer, base)
    base.config.use_cache = False
    model = CoconutQwen(base, latent_id=ids[LATENT_TOKEN])
    if cfg.get("grad_ckpt", True):
        model.gradient_checkpointing_enable()
    # inputs must land on the module that holds the input embeddings
    device = model.get_input_embeddings().weight.device

    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

    # ---------- Phase (a): perception warmup ----------
    def run_phase(records, mode, stages, epochs_per_stage, tag):
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        total_steps = 0
        for stage in stages:
            ds = RavenLatentDataset(records, processor,
                                    latent_per_step=cfg.get("latent_per_step", 2),
                                    stage=stage, mode=mode)
            sampler = torch.utils.data.distributed.DistributedSampler(ds) if world > 1 else None
            dl = DataLoader(ds, batch_size=cfg["batch_size"], sampler=sampler,
                            shuffle=(sampler is None),
                            collate_fn=lambda b: collate(b, pad_id))
            sched = get_cosine_schedule_with_warmup(opt, 0, max(1, len(dl) * epochs_per_stage))
            for ep in range(epochs_per_stage):
                model.train()
                for step, batch in enumerate(dl):
                    batch = {k: v.to(device) for k, v in batch.items()}
                    out = model(**batch)
                    loss = out["loss"]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad()
                    total_steps += 1
                    if local_rank == 0 and step % cfg.get("log_every", 10) == 0:
                        print(f"[{tag}][stage {stage}][ep {ep}][step {step}] loss={loss.item():.4f}",
                              flush=True)
                    if args.smoke and step >= 2:
                        break
                if args.smoke:
                    break
        if local_rank == 0:
            outp = os.path.join(cfg["out_dir"], f"sft_{tag}")
            os.makedirs(outp, exist_ok=True)
            model.base.save_pretrained(outp)
            processor.save_pretrained(outp)
            print(f"[{tag}] saved -> {outp}", flush=True)

    perc = load_jsonl(cfg["perception_jsonl"])
    latent = load_jsonl(cfg["latent_jsonl"])
    if args.smoke:
        perc, latent = perc[:6], latent[:6]

    run_phase(perc, "perception", stages=[0], epochs_per_stage=cfg.get("perc_epochs", 1),
              tag="perception")
    # curriculum stages 0..max_latent_stage (0 = pure text CoT, then fold steps in)
    curric = list(range(0, cfg.get("max_latent_stage", 3) + 1))
    run_phase(latent, "latent", stages=curric,
              epochs_per_stage=cfg.get("stage_epochs", 1), tag="coconut")


if __name__ == "__main__":
    main()
