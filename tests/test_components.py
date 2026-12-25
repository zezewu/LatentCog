"""Synthetic fixtures only. No model, dataset or network access required."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from raven_const import parse_entities, answer_panel_attr_vector

try:
    import torch
except ImportError:
    torch = None


class PanelTests(unittest.TestCase):
    def test_two_objects(self):
        obj = '<Entity Type="2" Size="1" Color="3" Angle="4" bbox="[0,0,1,1]"/>'
        xml = "<Data>" + "<Panel/>"*8 + "<Panel>" + obj*2 + "</Panel></Data>"
        panels = parse_entities(xml)
        self.assertEqual(len(panels), 9)
        self.assertEqual(answer_panel_attr_vector(panels),
                         dict(type=2, size=1, color=3, angle=4, count=1))

    def test_empty_answer(self):
        self.assertEqual(set(answer_panel_attr_vector([]).values()), {0})


@unittest.skipIf(torch is None, "Install PyTorch for reward tests")
class RewardTests(unittest.TestCase):
    def test_outcome(self):
        from latent_rewards import compute_reward
        scores, _ = compute_reward(["Answer: 4", "Answer: 2", "unknown"], [4, 3, 0])
        self.assertEqual(scores.tolist(), [1, 0, 0])

    def test_probe_and_fallback(self):
        import verl_reward as reward
        model = reward.LinearProber(3)
        with torch.no_grad():
            for param in model.parameters():
                param.zero_()
        info = dict(latent_state=[0., 0., 0.], attr_labels=dict.fromkeys(reward.ATTRS, 0))
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "probe.pt")
            torch.save(dict(hidden=3, state_dict=model.state_dict()), path)
            with patch.dict(os.environ, LSC_PROBER=path), patch.object(
                    reward, "_PROBER", dict(bundle=None, loaded=False)):
                self.assertEqual(reward.compute_score("", "Answer: 1", 1), 1.)
                self.assertAlmostEqual(reward.compute_score("", "Answer: 1", 1, info), 1.3)
                info["attr_labels"]["size"] = 1
                self.assertAlmostEqual(reward.compute_score("", "Answer: 1", 1, info), 1.24)
