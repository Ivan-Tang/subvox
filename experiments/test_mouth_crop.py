import unittest

import numpy as np

from mouth_crop import estimate_pose, repaired_frames


class MouthCropTests(unittest.TestCase):
    def test_pose_reverses_camera_roll_scale_and_translation(self):
        reference = np.array([[-37, 0], [-16, 0], [16, 0], [37, 0]])
        rotation = np.array([[0.8, -0.6], [0.6, 0.8]])
        observed = reference @ rotation.T * 2.3 + [200, 134]
        pose = estimate_pose(observed)
        np.testing.assert_allclose(observed @ pose[:, :2].T + pose[:, 2], reference, atol=1e-6)
        self.assertIsNone(estimate_pose(np.ones((4, 2))))

    def test_gap_repair_preserves_frame_count_and_order(self):
        transform = np.eye(2, 3)
        inputs = [None, transform, None, transform * 3, None, None, None, transform, None]
        output = list(repaired_frames(enumerate(inputs), max_gap=2))
        self.assertEqual([image for image, _, _ in output], list(range(len(inputs))))
        self.assertEqual([status for _, _, status in output], [
            "interpolated", "detected", "interpolated", "detected", "missing",
            "missing", "missing", "detected", "interpolated",
        ])
        np.testing.assert_array_equal(output[2][1], transform * 2)
        self.assertTrue(all(output[i][1] is None for i in (4, 5, 6)))
        self.assertEqual(list(repaired_frames([(0, None)], max_gap=2)), [(0, None, "missing")])
