import json
import unittest

import torch
from data import make_dataset
from runtime import ROOT, load_spec, load_trained_model


class ProjectContract(unittest.TestCase):
    def test_seeded_data_and_checkpoint_produce_finite_predictions(self):
        torch.set_num_threads(1)
        spec = load_spec()
        inputs, _ = make_dataset(8, 9001)
        again, _ = make_dataset(8, 9001)
        self.assertTrue(torch.equal(inputs, again))
        self.assertEqual(list(inputs.shape[1:]), spec["input_shape"])
        _, model = load_trained_model()
        with torch.no_grad():
            self.assertTrue(torch.isfinite(model(inputs)).all())
        metrics = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
        self.assertTrue(metrics["quality_passed"])
        self.assertGreater(metrics["parameters"], 100)


if __name__ == "__main__":
    unittest.main()
