#!/usr/bin/env python3
"""Train the LinearProber used by the perception-probing consistency reward.

It collects (latent_thinking_state, answer-panel attribute labels) pairs by running the
Stage-1 Coconut model over latent_rl_train samples with `n_latent` latent slots appended,
pooling the latent thinking states via CoconutQwen.latent_states (which merges vision and
resolves the continuous thoughts), then fits the multi-head linear prober. The fitted
prober is saved so verl_reward.py can load and score rollouts with it.

Probe accuracy measures linear decodability of the selected attributes.
"""
import argparse, json, os
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image

from coconut_qwen import CoconutQwen, add_latent_tokens, LATENT_TOKEN

ATTRS = ["type", "size", "color", "angle", "count"]
IMG = "<|vision_start|><|image_pad|><|vision_end|>"


def load_jsonl(p, n=0):
    out = []
    with open(p) as f:
        for i, l in enumerate(f):
            if n and i >= n:
                break
            out.append(json.loads(l))
    return out


def build_inputs(processor, rec, n_latent):
    """Manual prompt (base model has no chat template): two image placeholders + question,
    then `n_latent` <|latent|> slots whose resolved hidden states we probe."""
    imgs = [Image.open(p).convert("RGB") for p in rec["images"]]
    txt = f"{IMG}{IMG}\n{rec['prompt']}\n" + LATENT_TOKEN * n_latent
    return processor(text=[txt], images=imgs, return_tensors="pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft_ckpt", required=True)
    ap.add_argument("--rl_jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_samples", type=int, default=2000)
    ap.add_argument("--n_latent", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(args.sft_ckpt, trust_remote_code=False)
    # shard across visible GPUs
    base = AutoModelForImageTextToText.from_pretrained(
        args.sft_ckpt, dtype=torch.bfloat16, trust_remote_code=False,
        device_map="auto", attn_implementation="eager")
    base.config.use_cache = False
    ids = add_latent_tokens(processor.tokenizer, base)
    model = CoconutQwen(base, latent_id=ids[LATENT_TOKEN]).eval()
    device = model.get_input_embeddings().weight.device

    recs = load_jsonl(args.rl_jsonl, n=(6 if args.smoke else args.n_samples))
    H = base.config.text_config.hidden_size if hasattr(base.config, "text_config") \
        else base.config.hidden_size
    prober = LinearProber_from(H).to(device)

    # ---- collect vision-grounded latent states via the proper Coconut path ----
    feats, labels = [], {a: [] for a in ATTRS}
    for rec in recs:
        enc = build_inputs(processor, rec, args.n_latent).to(device)
        latent = model.latent_states(               # (1,H) pooled over <|latent|> slots
            input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
            pixel_values=enc.get("pixel_values"), image_grid_thw=enc.get("image_grid_thw"),
            n_latent=args.n_latent)
        feats.append(latent.float().cpu())
        for a in ATTRS:
            labels[a].append(int(rec["attr_labels"][a]))

    X = torch.cat(feats, dim=0).to(device)
    # Sanitize + standardize the probe inputs. The bf16 backbone can emit large / non-finite
    # activations; feeding those straight into CE gives NaN loss. Replace non-finite values,
    # then z-score per feature (standard practice for linear probing) for a stable fit.
    X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mu, std = X.mean(0, keepdim=True), X.std(0, keepdim=True).clamp_min(1e-6)
    X = (X - mu) / std
    Y = {a: torch.tensor(labels[a], device=device) for a in ATTRS}

    # ---- fit the linear prober ----
    opt = torch.optim.Adam(prober.parameters(), lr=1e-3)
    for ep in range(1 if args.smoke else args.epochs):
        opt.zero_grad()
        loss = prober.loss(X, Y)
        loss.backward(); opt.step()
        acc = prober.consistency_scores(X, Y).mean().item()
        print(f"[prober][ep {ep}] loss={loss.item():.4f} consistency={acc:.3f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        # persist standardization stats too — the reward-time prober must apply the SAME
        # nan_to_num + z-score to rollout latents before scoring, or inputs won't match.
        torch.save({"state_dict": prober.state_dict(), "hidden": H,
                     "mu": mu.cpu(), "std": std.cpu()}, f)
    print(f"saved prober -> {args.out}")


def LinearProber_from(H):
    # imported here so the module has no import-time torch-CUDA cost when only inspected
    from latent_rewards import LinearProber
    return LinearProber(H)


if __name__ == "__main__":
    main()
