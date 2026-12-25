#!/usr/bin/env python3
"""Convert latent_rl_*.jsonl into the parquet layout verl expects for RL.

verl reads a parquet with (at least) columns:
  prompt        -- list[{role,content}] chat messages (multimodal content allowed)
  data_source   -- str tag (routes to our custom reward)
  reward_model  -- {"style": "rule", "ground_truth": "<gold idx>"}
  extra_info    -- dict; we stash attr_labels for the probing reward + the image paths
  images        -- list[str] absolute image paths (verl multimodal loads these)
"""
import argparse, json, os
import pandas as pd

QUESTION = (
    "Solve this Raven's Progressive Matrix. The 3x3 grid has its bottom-right cell "
    "missing. Pick which of the 8 candidates (indices 0-7) completes the pattern. "
    "Think, then end with 'Answer: <index>'."
)


def convert(in_jsonl, out_parquet, max_n=0):
    rows = []
    with open(in_jsonl) as f:
        for i, line in enumerate(f):
            if max_n and i >= max_n:
                break
            r = json.loads(line)
            content = [{"type": "image", "image": r["images"][0]},
                       {"type": "image", "image": r["images"][1]},
                       {"type": "text", "text": QUESTION}]
            rows.append({
                "data_source": "raven_latent",
                "prompt": [{"role": "user", "content": content}],
                "images": r["images"],
                "ability": "visual_reasoning",
                "reward_model": {"style": "rule", "ground_truth": str(r["target"])},
                "extra_info": {"id": r["id"], "config": r["config"],
                               "attr_labels": r["attr_labels"], "target": r["target"]},
            })
    os.makedirs(os.path.dirname(out_parquet) or ".", exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_parquet)
    print(f"wrote {len(rows)} rows -> {out_parquet}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True)
    ap.add_argument("--out_parquet", required=True)
    ap.add_argument("--max_n", type=int, default=0)
    args = ap.parse_args()
    convert(args.in_jsonl, args.out_parquet, args.max_n)
