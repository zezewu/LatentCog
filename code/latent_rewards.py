"""Answer accuracy and linear-probe consistency for the RAVEN prototype."""
import re
import torch
import torch.nn as nn
from raven_const import ATTR_CARD

ATTRS = ["type", "size", "color", "angle"]
COUNT_CARD = 9


class LinearProber(nn.Module):
    """One linear classifier head per perceptual attribute, over a latent hidden vector.

    ModuleDict keys are prefixed (`h_`) because names like "type" collide with reserved
    nn.Module attribute names and are rejected by add_module.
    """
    def __init__(self, hidden_size):
        super().__init__()
        heads = {a: nn.Linear(hidden_size, ATTR_CARD[a]) for a in ATTRS}
        heads["count"] = nn.Linear(hidden_size, COUNT_CARD)
        self.heads = nn.ModuleDict({f"h_{a}": m for a, m in heads.items()})

    def forward(self, latent):
        # latent: (B, H) pooled latent thinking state
        return {a[2:]: head(latent) for a, head in self.heads.items()}

    def loss(self, latent, labels):
        """labels: dict attr -> (B,) long tensor. Returns scalar CE loss (prober training)."""
        logits = self(latent)
        total = 0.0
        for a, lg in logits.items():
            total = total + nn.functional.cross_entropy(lg, labels[a])
        return total / len(logits)

    @torch.no_grad()
    def consistency_scores(self, latent, labels):
        """Per-sample fraction of attributes decoded correctly -> in [0,1]. (B,)"""
        logits = self(latent)
        B = latent.size(0)
        correct = torch.zeros(B, device=latent.device)
        for a, lg in logits.items():
            correct += (lg.argmax(-1) == labels[a]).float()
        return correct / len(logits)


ANS_RE = re.compile(r"[Aa]nswer\s*[:=]?\s*([0-7])")


def extract_answer(text):
    """Return the chosen index (0-7) parsed from generated text, or None."""
    m = ANS_RE.search(text)
    if m:
        return int(m.group(1))
    # fallback: last standalone digit 0-7
    digs = re.findall(r"\b([0-7])\b", text)
    return int(digs[-1]) if digs else None


def compute_reward(gen_texts, gold_targets, latent_states=None, attr_labels=None,
                   prober=None, w_outcome=1.0, w_probe=0.3):
    """Combine outcome + probing-consistency rewards.

    Args:
      gen_texts:     list[str] decoded generations (one per rollout).
      gold_targets:  list[int] gold answer indices.
      latent_states: (N, H) tensor of pooled latent thinking states, or None.
      attr_labels:   dict attr -> (N,) long tensor of gold answer-panel attributes.
      prober:        trained LinearProber, or None to skip the probing term.
    Returns:
      rewards: (N,) float tensor; info: dict of component means for logging.
    """
    N = len(gen_texts)
    device = latent_states.device if latent_states is not None else "cpu"
    outcome = torch.zeros(N, device=device)
    for i, (txt, gold) in enumerate(zip(gen_texts, gold_targets)):
        pred = extract_answer(txt)
        outcome[i] = 1.0 if (pred is not None and pred == gold) else 0.0

    probe = torch.zeros(N, device=device)
    if prober is not None and latent_states is not None and attr_labels is not None:
        probe = prober.consistency_scores(latent_states, attr_labels)

    rewards = w_outcome * outcome + w_probe * probe
    info = {
        "reward/mean": rewards.mean().item(),
        "reward/outcome_acc": outcome.mean().item(),
        "reward/probe_consistency": probe.mean().item(),
    }
    return rewards, info
