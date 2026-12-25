"""Cross-check reported aggregates and compute descriptive differences."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(name, expected):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    data = {r.pop("method"): {k: float(v) for k, v in r.items()} for r in rows}
    if len(data) != expected or len(rows) != expected:
        raise ValueError(f"Unexpected rows in {name}")
    return data


def main():
    main_table = read("iraven", 4)
    transfer = read("transfer", 5)
    ablation = read("ablation", 4)
    for key in ("latent_rl_no_probe", "latentcog"):
        for field in ("mean_accuracy_pct", "probe_accuracy_pct", "latency_ms"):
            if main_table[key][field] != ablation[key][field]:
                raise ValueError(f"Mismatch for {key} in {field}")
        ref = "latentcog_replay5" if key == "latentcog" else key
        if transfer[ref]["pgm_extrap"] != ablation[key]["pgm_extrap"]:
            raise ValueError(f"PGM extrapolation mismatch for {key}")
    print("Shared values agree across tables. Using published aggregates only.")
    ours = main_table["latentcog"]
    for key in ("text_cot_rl", "latent_rl_no_probe"):
        base = main_table[key]
        print(f"LatentCog vs {key}")
        for field in ("mean_accuracy_pct", "probe_accuracy_pct"):
            print(f"  {field} difference = {ours[field]-base[field]:+.1f} pp")
        for field in ("generated_positions", "latency_ms"):
            print(f"  {field} change = {100*(ours[field]/base[field]-1):+.1f}%")


if __name__ == "__main__":
    main()
