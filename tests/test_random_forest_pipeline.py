"""Quick tests for Sahila Sariyeva's Random Forest code; no UCI download needed."""
import unittest

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data import participant_folds
from src.random_forest_pipeline import cross_validate_grid, make_pipeline


class RandomForestPipelineTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.subjects = np.repeat(np.arange(1, 7), 30)
        self.y = np.tile(np.arange(1, 7), 30)
        centers = rng.normal(scale=5, size=(6, 6))
        self.X = centers[self.y - 1] + rng.normal(scale=0.3, size=(180, 6))

    def test_pipeline_is_fixed_seed_rf_without_scaling(self):
        model = make_pipeline(n_estimators=7, max_depth=3)
        self.assertIsInstance(model, Pipeline)
        self.assertEqual(list(model.named_steps), ["rf"])
        rf = model.named_steps["rf"]
        self.assertIsInstance(rf, RandomForestClassifier)
        self.assertEqual(rf.n_estimators, 7)
        self.assertEqual(rf.max_depth, 3)
        self.assertEqual(rf.random_state, 42)
        self.assertTrue(rf.bootstrap)
        self.assertEqual(rf.n_jobs, 1)

    def test_cv_folds_keep_participants_disjoint(self):
        for train_idx, val_idx in participant_folds(self.X, self.y, self.subjects, n_splits=3):
            self.assertFalse(set(self.subjects[train_idx]) & set(self.subjects[val_idx]))

    def test_search_is_deterministic_and_uses_training_only(self):
        # Small grid and only six subjects keep the test fast.
        from unittest.mock import patch
        def three_folds(X, y, subjects):
            return participant_folds(X, y, subjects, n_splits=3)
        grid = {"rf__n_estimators": [5, 9],
                "rf__max_depth": [2], "rf__min_samples_leaf": [1]}
        with patch("src.random_forest_pipeline.participant_folds", three_folds):
            search1, table, groups, _ = cross_validate_grid(
                self.X, self.y, self.subjects, param_grid=grid)
            search2, _, _, _ = cross_validate_grid(
                self.X, self.y, self.subjects, param_grid=grid)
        self.assertEqual(len(table), 2)
        self.assertEqual(len(groups), 3)
        self.assertEqual(search1.best_params_, search2.best_params_)
        np.testing.assert_allclose(search1.cv_results_["mean_test_score"],
                                   search2.cv_results_["mean_test_score"])
        self.assertTrue(table["cv_macro_f1_mean"].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
