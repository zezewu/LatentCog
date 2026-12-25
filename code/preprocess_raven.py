#!/usr/bin/env python3
"""Stage-0: preprocess RAVEN parquet into training-ready JSONL + extracted images.

Produces, per split (train/val/test) merged across all 7 configs:

  perception_sft.jsonl   -- Stage-1 grounding: image -> structured perception metadata
                            THEN the answer. Teaches the model to *see* before it reasons.
  latent_sft.jsonl       -- Stage-1 Coconut curriculum: image + question, a textual CoT
                            (reasoning chain derived from the rules) and the answer. The
                            Coconut trainer progressively replaces CoT tokens with latent
                            thinking states using the `n_latent_stage` curriculum.
  latent_rl.jsonl        -- Stage-2 RL prompts: image + question + the dense answer-panel
                            attribute vector (type/size/color/angle/count) used by the
                            linear-prober consistency reward, plus the gold answer index.

Images are written once to  images/<split>/<id>_matrix.png  (the 3x3 with a blank 9th
cell) and <id>_choices.png (the 8 options tiled). We compose a single VLM-friendly image.

Usage:
  python preprocess_raven.py --raven_dir <RAVEN_hf> --out_dir <data/processed> \
      [--configs center_single ...] [--max_per_split N]
"""
import argparse, io, json, os
import pyarrow.parquet as pq
from PIL import Image
from raven_const import (
    parse_entities, context_panels_text, structure_label,
    panel_to_text, answer_panel_attr_vector, CONFIGS,
    TYPE_VALUES, SIZE_VALUES, COLOR_VALUES, ANGLE_VALUES,
)

SPLITS = {"train": "train", "val": "validation", "test": "test"}
PANEL_PX = 160  # RAVEN panels are 160x160


def _load_png(cell):
    return Image.open(io.BytesIO(cell["bytes"])).convert("L")


def compose_matrix(panels_imgs):
    """Tile 8 context panels into a 3x3 grid; 9th cell is a '?' placeholder (blank box)."""
    canvas = Image.new("L", (PANEL_PX * 3, PANEL_PX * 3), color=255)
    for i, img in enumerate(panels_imgs[:8]):
        r, c = i // 3, i % 3
        canvas.paste(img.resize((PANEL_PX, PANEL_PX)), (c * PANEL_PX, r * PANEL_PX))
    # blank 9th cell with a border already there via white bg
    return canvas


def compose_choices(choice_imgs):
    """Tile 8 answer choices into a 2x4 grid, labeled implicitly by position 0..7."""
    cols, rows = 4, 2
    canvas = Image.new("L", (PANEL_PX * cols, PANEL_PX * rows), color=255)
    for i, img in enumerate(choice_imgs[:8]):
        r, c = i // cols, i % cols
        canvas.paste(img.resize((PANEL_PX, PANEL_PX)), (c * PANEL_PX, r * PANEL_PX))
    return canvas


def build_cot(panels, target):
    """Derive a short textual chain-of-thought from the symbolic annotation.

    This is the *text* CoT that Coconut curriculum gradually folds into latent states.
    We describe the row-wise pattern then the deduced answer attributes.
    """
    rows = [panels[0:3], panels[3:6], panels[6:9]]
    steps = []
    for ri, row in enumerate(rows[:2]):  # first two full rows establish the rule
        desc = " | ".join(panel_to_text(c) for c in row)
        steps.append(f"Row {ri+1}: {desc}")
    ans = panels[8] if len(panels) > 8 else []
    steps.append(f"Applying the same row-wise transformation, the missing cell must be: {panel_to_text(ans)}")
    steps.append(f"Matching this against the 8 choices gives option {target}.")
    return " ".join(steps)


PERCEPTION_PROMPT = (
    "You are given a Raven's Progressive Matrix (a 3x3 grid; the bottom-right cell is missing) "
    "and 8 candidate answers. First describe what you perceive in each cell precisely "
    "(object shape, size, color, rotation angle, count), then reason about the rule, "
    "then choose the answer index (0-7)."
)
QUESTION_PROMPT = (
    "Solve this Raven's Progressive Matrix. The 3x3 grid has its bottom-right cell missing. "
    "Pick which of the 8 candidates (indices 0-7) completes the pattern."
)


def process_config(raven_dir, cfg_dir, split_file, split_name, img_root, writers, max_n):
    path = os.path.join(raven_dir, cfg_dir, f"{split_file}-00000-of-00001.parquet")
    if not os.path.exists(path):
        print(f"  [skip] missing {path}")
        return 0
    pf = pq.ParquetFile(path)
    n = 0
    for batch in pf.iter_batches(batch_size=64):
        rows = batch.to_pylist()
        for row in rows:
            if max_n and n >= max_n:
                return n
            uid = f"{cfg_dir}_{row['id']}"
            panels = parse_entities(row["metadata"])
            target = int(row["target"])

            # compose + save images once
            mat = compose_matrix([_load_png(p) for p in row["panels"]])
            cho = compose_choices([_load_png(c) for c in row["choices"]])
            mat_p = os.path.join(img_root, f"{uid}_matrix.png")
            cho_p = os.path.join(img_root, f"{uid}_choices.png")
            mat.save(mat_p); cho.save(cho_p)

            struct = structure_label(row["structure"])
            perc_meta = context_panels_text(panels)
            cot = build_cot(panels, target)
            attr_vec = answer_panel_attr_vector(panels)

            common_imgs = [mat_p, cho_p]

            # ---- perception_sft: metadata grounding then answer ----
            writers["perception"].write(json.dumps({
                "id": uid, "config": CONFIGS.get(cfg_dir, cfg_dir), "images": common_imgs,
                "prompt": PERCEPTION_PROMPT,
                "response": (
                    f"Structure: {struct}\nPerception of the 8 context cells:\n{perc_meta}\n"
                    f"Reasoning: {cot}\nAnswer: {target}"
                ),
                "target": target,
            }) + "\n")

            # ---- latent_sft: question + CoT + answer (Coconut curriculum input) ----
            writers["latent"].write(json.dumps({
                "id": uid, "config": CONFIGS.get(cfg_dir, cfg_dir), "images": common_imgs,
                "prompt": QUESTION_PROMPT,
                "cot": cot,               # steps folded into latent tokens progressively
                "answer": f"Answer: {target}",
                "target": target,
            }) + "\n")

            # ---- latent_rl: prompt + reward supervision (attr vector + gold) ----
            writers["rl"].write(json.dumps({
                "id": uid, "config": CONFIGS.get(cfg_dir, cfg_dir), "images": common_imgs,
                "prompt": QUESTION_PROMPT,
                "target": target,
                "attr_labels": attr_vec,  # linear-prober consistency reward target
            }) + "\n")
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raven_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS.keys()))
    ap.add_argument("--max_per_split", type=int, default=0,
                    help="cap rows per (config,split); 0 = all. Use small value for smoke test.")
    args = ap.parse_args()

    for split_name, split_file in SPLITS.items():
        img_root = os.path.join(args.out_dir, "images", split_name)
        os.makedirs(img_root, exist_ok=True)
        os.makedirs(args.out_dir, exist_ok=True)
        writers = {
            "perception": open(os.path.join(args.out_dir, f"perception_sft_{split_name}.jsonl"), "w"),
            "latent":     open(os.path.join(args.out_dir, f"latent_sft_{split_name}.jsonl"), "w"),
            "rl":         open(os.path.join(args.out_dir, f"latent_rl_{split_name}.jsonl"), "w"),
        }
        total = 0
        for cfg in args.configs:
            c = process_config(args.raven_dir, cfg, split_file, split_name,
                               img_root, writers, args.max_per_split)
            print(f"[{split_name}] {cfg}: {c} samples")
            total += c
        for w in writers.values():
            w.close()
        print(f"[{split_name}] TOTAL {total} samples\n")


if __name__ == "__main__":
    main()
