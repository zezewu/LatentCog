"""Per-example reward. The caller must supply latent states for probe scoring."""
import os
import torch
from latent_rewards import extract_answer, LinearProber

_W_OUTCOME = 1.0
_W_PROBE = 0.3
ATTRS = ["type", "size", "color", "angle", "count"]

# lazily-loaded prober bundle: {"model", "mu", "std"} or None if unavailable
_PROBER = {"bundle": None, "loaded": False}
# default resolves to <repo>/checkpoints/prober.pt (this file lives in <repo>/code/);
# override with the LSC_PROBER env var.
_DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints", "prober.pt")


def _get_prober():
    """Load the saved prober once (state_dict + standardization stats)."""
    if _PROBER["loaded"]:
        return _PROBER["bundle"]
    _PROBER["loaded"] = True
    path = os.environ.get("LSC_PROBER", _DEFAULT_PATH)
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        ckpt = torch.load(f, map_location="cpu", weights_only=True)
    model = LinearProber(ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    _PROBER["bundle"] = {"model": model, "mu": ckpt.get("mu"), "std": ckpt.get("std")}
    return _PROBER["bundle"]


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    """Scalar reward for one rollout. verl sums/normalizes these into the advantage."""
    extra_info = extra_info or {}
    # ---- outcome (hard) reward ----
    pred = extract_answer(solution_str)
    outcome = 1.0 if (pred is not None and int(pred) == int(ground_truth)) else 0.0

    # ---- perception-probing consistency reward (if latent state provided) ----
    probe = 0.0
    latent = extra_info.get("latent_state", None)
    bundle = _get_prober()
    if latent is not None and bundle is not None and "attr_labels" in extra_info:
        with torch.no_grad():
            lt = torch.as_tensor(latent, dtype=torch.float32, device="cpu").view(1, -1)
            lt = torch.nan_to_num(lt, nan=0.0, posinf=0.0, neginf=0.0)
            if bundle["mu"] is not None:  # apply the SAME standardization used at fit time
                lt = (lt - bundle["mu"]) / bundle["std"]
            labels = {a: torch.tensor([int(extra_info["attr_labels"][a])]) for a in ATTRS}
            probe = bundle["model"].consistency_scores(lt, labels).item()

    return _W_OUTCOME * outcome + _W_PROBE * probe
