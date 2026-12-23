"""Tests for semantic nearest-class ranking."""

import unittest

import torch

from src.similar_classes import find_similar_classes


class SimilarityTests(unittest.TestCase):
    def test_ranks_other_classes_and_excludes_self(self):
        names = ["alpha", "beta", "gamma"]
        embeddings = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])

        result = find_similar_classes(names, embeddings, top_n=2)

        self.assertEqual(result["alpha"], ["beta", "gamma"])
        self.assertNotIn("alpha", result["alpha"])
        self.assertEqual(len(result["beta"]), 2)

    def test_caps_neighbors_and_supports_zero(self):
        names = ["alpha", "beta"]
        embeddings = torch.eye(2)

        self.assertEqual(
            find_similar_classes(names, embeddings, top_n=10),
            {"alpha": ["beta"], "beta": ["alpha"]},
        )
        self.assertEqual(find_similar_classes(names, embeddings, top_n=0), {
            "alpha": [],
            "beta": [],
        })

    def test_rejects_mismatched_names_and_embeddings(self):
        with self.assertRaises(ValueError):
            find_similar_classes(["alpha"], torch.eye(2))


if __name__ == "__main__":
    unittest.main()
