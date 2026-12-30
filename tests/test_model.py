import unittest

from autoclipper.model import HighlightRanker, normalize_features, train_ranker


class ModelTest(unittest.TestCase):
    def test_normalization_and_prediction(self):
        model = HighlightRanker([0.8, 0.8, 0.4], -0.8)
        low = model.predict([-60.0, 0.0, 0.0])
        high = model.predict([-20.0, 15.0, 0.25])
        self.assertGreater(high, low)

    def test_normalization_bounds(self):
        self.assertEqual(normalize_features([-100.0, -1.0, -1.0]), [0.0, 0.0, 0.0])
        self.assertEqual(normalize_features([0.0, 100.0, 1.0]), [1.0, 1.0, 1.0])

    def test_training_produces_a_model(self):
        model = train_ranker(
            [
                ([-60.0, 0.0, 0.0], 0.0),
                ([-20.0, 15.0, 0.25], 1.0),
            ],
            epochs=100,
            learning_rate=0.2,
        )
        self.assertGreater(model.predict([-20.0, 15.0, 0.25]), model.predict([-60.0, 0.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
