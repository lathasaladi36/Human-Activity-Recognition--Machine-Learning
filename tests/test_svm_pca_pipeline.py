import unittest

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.svm_pca_pipeline import PCATransformer, make_pipeline


def synthetic_data(n_subjects=6, per_subject=30, n_features=12, seed=42):
    """Small 6-class dataset with participant IDs, no real data needed."""
    rng = np.random.default_rng(seed)
    n = n_subjects * per_subject
    y = np.tile(np.arange(1, 7), n // 6 + 1)[:n]
    centers = rng.normal(scale=4.0, size=(6, n_features))
    X = centers[y - 1] + rng.normal(size=(n, n_features))
    subjects = np.repeat(np.arange(1, n_subjects + 1), per_subject)
    return X, y, subjects


class SVMPCAPipelineTests(unittest.TestCase):
    def setUp(self):
        self.X, self.y, self.subjects = synthetic_data()

    def test_baseline_has_no_pca_step(self):
        model = make_pipeline(C=10)
        self.assertIsInstance(model, Pipeline)
        self.assertNotIn("pca", model.named_steps)
        svm = model.named_steps["svm"]
        self.assertIsInstance(svm, SVC)
        self.assertEqual((svm.kernel, svm.C, svm.gamma), ("rbf", 10, "scale"))

    def test_pca_pipeline_uses_student_pca_and_clones(self):
        model = make_pipeline(C=1, n_components=5)
        self.assertIsInstance(model.named_steps["pca"], PCATransformer)
        cloned = clone(model)
        self.assertEqual(cloned.named_steps["pca"].n_components, 5)
        cloned.fit(self.X, self.y)
        self.assertEqual(cloned.named_steps["pca"].transform(self.X).shape, (len(self.X), 5))

    def test_student_pca_matches_sklearn_up_to_sign(self):
        ours = PCATransformer(n_components=4).fit(self.X).transform(self.X)
        ref = PCA(n_components=4).fit(self.X).transform(self.X)
        for j in range(4):
            sign = np.sign(ours[:, j] @ ref[:, j])
            np.testing.assert_allclose(ours[:, j], sign * ref[:, j], atol=1e-8)

    def test_pca_learns_only_from_training_rows(self):
        train, val = self.X[:120], self.X[120:]
        model = make_pipeline(n_components=3).fit(train, self.y[:120])
        pca = model.named_steps["pca"].pca_
        scaled_train = model.named_steps["scaler"].transform(train)
        np.testing.assert_allclose(pca.mean_, scaled_train.mean(axis=0), atol=1e-12)
        before = pca.components_.copy()
        model.predict(val)
        np.testing.assert_array_equal(pca.components_, before)

    def test_learns_separable_data_and_is_deterministic(self):
        first = make_pipeline(C=10, n_components=5).fit(self.X, self.y).predict(self.X)
        second = make_pipeline(C=10, n_components=5).fit(self.X, self.y).predict(self.X)
        np.testing.assert_array_equal(first, second)
        self.assertGreater(np.mean(first == self.y), 0.9)


if __name__ == "__main__":
    unittest.main()