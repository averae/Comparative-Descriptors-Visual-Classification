"""Tests for few-shot descriptor filtering and its baseline fallback."""

import unittest

import torch

from src.descriptor_filter import filter_descriptors


class FilteringTests(unittest.TestCase):
    def setUp(self):
        self.names = ["alpha", "beta"]
        self.support = {
            "alpha": torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
            "beta": torch.tensor([[0.0, 1.0], [0.0, 1.0]]),
        }
        self.class_prompts = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

    def test_thresholds_descriptors_and_keeps_top_k(self):
        descriptors = {
            "alpha": torch.tensor([[0.9, 0.1], [1.0, 0.0], [-1.0, 0.0]])
        }

        result = filter_descriptors(
            self.names, self.support, descriptors, self.class_prompts, top_k=1
        )

        self.assertEqual(result["alpha"].shape, (1, 2))
        torch.testing.assert_close(result["alpha"], torch.tensor([[1.0, 0.0]]))
        torch.testing.assert_close(result["beta"], self.class_prompts[1:2])

    def test_falls_back_when_no_descriptor_meets_threshold(self):
        descriptors = {"alpha": torch.tensor([[-1.0, 0.0]])}

        result = filter_descriptors(
            self.names, self.support, descriptors, self.class_prompts
        )

        torch.testing.assert_close(result["alpha"], self.class_prompts[0:1])

    def test_rejects_nonpositive_top_k(self):
        with self.assertRaises(ValueError):
            filter_descriptors(
                self.names, self.support, {}, self.class_prompts, top_k=0
            )


if __name__ == "__main__":
    unittest.main()
