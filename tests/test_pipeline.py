import unittest

from autoclipper.model import HighlightRanker
from autoclipper.pipeline import (
    score_windows,
    select_candidates,
    select_windows,
)


class PipelineTest(unittest.TestCase):
    def test_semantic_scores_are_combined_with_activity(self):
        model = HighlightRanker([0.0, 0.0, 0.0], 0.0)
        features = [[-60.0, 0.0, 0.0] for _ in range(20)]
        activity_only = score_windows(
            features,
            model,
            clip_duration=10,
            step=10,
        )
        semantic = [0.0] * 10 + [1.0] * 10
        semantic_only = score_windows(
            features,
            model,
            clip_duration=10,
            step=10,
            semantic_scores=semantic,
            semantic_weight=1.0,
        )
        self.assertEqual(activity_only[0][1], 0.0)
        self.assertGreater(semantic_only[1][0], semantic_only[0][0])
        self.assertEqual(semantic_only[1][1], 10.0)

    def test_static_ending_is_penalized(self):
        model = HighlightRanker([0.8, 0.8, 0.4], -0.8)
        features = (
            [[-20.0, 15.0, 0.25] for _ in range(20)]
            + [[-60.0, 0.0, 0.0] for _ in range(10)]
        )
        candidates = score_windows(
            features,
            model,
            clip_duration=10,
            step=10,
        )
        middle = next(candidate for candidate in candidates if candidate[1] == 10.0)
        ending = next(candidate for candidate in candidates if candidate[1] == 20.0)
        self.assertGreater(middle[0], ending[0])

    def test_sustained_moment_beats_single_spike(self):
        model = HighlightRanker([0.8, 0.8, 0.4], -0.8)
        features = [[-60.0, 0.0, 0.0] for _ in range(20)]
        features[2] = [-20.0, 15.0, 0.25]
        features[10:15] = [[-20.0, 15.0, 0.25] for _ in range(5)]
        candidates = score_windows(
            features,
            model,
            clip_duration=10,
            step=10,
        )
        self.assertGreater(candidates[1][0], candidates[0][0])

    def test_static_tail_is_penalized(self):
        model = HighlightRanker([0.8, 0.8, 0.4], -0.8)
        features = [
            [-20.0, 15.0, 0.25]
            if index < 20
            else [-60.0, 0.0, 0.0]
            for index in range(30)
        ]
        candidates = score_windows(
            features,
            model,
            clip_duration=20,
            step=10,
        )
        clean = next(candidate for candidate in candidates if candidate[1] == 0.0)
        static_tail = next(candidate for candidate in candidates if candidate[1] == 10.0)
        self.assertGreater(clean[0], static_tail[0])

    def test_sequential_windows_are_not_selected(self):
        model = HighlightRanker([0.8, 0.8, 0.4], -0.8)
        features = [
            [-20.0, 15.0, 0.25]
            if index < 120
            else [-60.0, 0.0, 0.0]
            for index in range(180)
        ]
        selected = select_windows(
            features,
            model,
            clip_duration=120,
            step=10,
            count=2,
        )
        self.assertEqual(len(selected), 1)

    def test_global_selection_uses_distinct_moments(self):
        model = HighlightRanker([0.8, 0.8, 0.4], -0.8)
        features = [
            [-20.0, 15.0, 0.25]
            if index < 120 or 150 <= index < 270
            else [-60.0, 0.0, 0.0]
            for index in range(301)
        ]
        selected = select_windows(
            features,
            model,
            clip_duration=120,
            step=10,
            count=2,
        )
        self.assertEqual(len(selected), 2)
        self.assertGreaterEqual(
            selected[1][1] - selected[0][2],
            30.0,
        )

    def test_global_candidates_choose_better_chunk_moment(self):
        candidates = [
            (0.25, 0.0, 120.0),
            (0.90, 300.0, 420.0),
            (0.85, 300.0, 420.0),
            (0.35, 150.0, 270.0),
        ]
        selected = select_candidates(
            candidates,
            clip_duration=120,
            count=1,
        )
        self.assertEqual(selected, [(0.90, 300.0, 420.0)])

    def test_distinct_windows_have_required_gap(self):
        model = HighlightRanker([0.8, 0.8, 0.4], -0.8)
        features = [
            [-20.0, 15.0, 0.25]
            if index < 120 or 180 <= index < 300
            else [-60.0, 0.0, 0.0]
            for index in range(300)
        ]
        selected = select_windows(
            features,
            model,
            clip_duration=120,
            step=10,
            count=2,
        )
        self.assertEqual(len(selected), 2)
        self.assertGreaterEqual(
            selected[1][1] - selected[0][2],
            30.0,
        )


if __name__ == "__main__":
    unittest.main()
