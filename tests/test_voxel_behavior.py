"""Regression tests for voxel goal selection across successive map updates."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from rclpy.clock import Clock
import torch

from rayfronts.behaviors.voxel_behavior import VoxelBehavior


def box(x, y, length=2):
    """Make a connected block of 0.5 m mapper voxels centered at (x, y, 4)."""
    return torch.cartesian_prod(
        torch.arange(-y - 1, -y + 1, 0.5),
        torch.arange(-5, -3, 0.5),
        torch.arange(x - length / 2, x + length / 2, 0.5),
    )


class VoxelBehaviorTest(unittest.TestCase):
    def setUp(self):
        clock = Clock()
        self.behavior = VoxelBehavior(lambda: clock)
        self.publishers = {'path': Mock(), 'voxel_bbox': Mock()}
        self.mapper = SimpleNamespace(
            encoder=SimpleNamespace(align_spatial_features_with_language=lambda x: x),
            vox_size=0.5,
        )
        self.locked = False
        self.points = {'target1': None, 'target2': None}

    def detect(self, *blocks, targets=('tower',)):
        points = torch.cat(blocks) if blocks else torch.empty(0, 3)
        self.mapper.global_vox_xyz = points
        self.mapper.global_vox_feat = torch.tensor([[1., 0.]]).repeat(len(points), 1)
        return self.behavior.condition_check(
            {'text': ['tower', 'road']}, targets, {'text': torch.eye(2)},
            self.mapper, self.publishers, {})

    def move(self, x, y=0):
        self.points['cur_pose'] = np.array([x, y, 4.])
        self.locked, self.points['target1'], self.points['target2'] = (
            self.behavior.execute(self.mapper, self.points, self.locked, self.publishers, {}))
        path = self.publishers['path'].publish.call_args.args[0]
        self.assertEqual(len(path.poses), 2)
        end = path.poses[-1].pose.position
        np.testing.assert_allclose([end.x, end.y, end.z], self.points['target2'])
        return self.points['target2']

    def test_arrival_credits_locked_cluster_despite_reordering(self):
        # The near face of the tower is closer than its center. A newly
        # detected object has a closer center and takes the tower's old ID.
        tower = box(40, 0, length=30)
        other = box(24, 13)
        self.assertTrue(self.detect(tower))
        np.testing.assert_allclose(self.move(0), [24, 0, 4])
        self.assertTrue(self.locked)
        self.assertTrue(self.detect(tower, other))
        np.testing.assert_allclose(self.move(20), [24, 0, 4])
        self.assertTrue(self.locked)
        self.assertTrue(self.detect(tower, other))
        np.testing.assert_allclose(self.move(24), [24, 0, 4])
        self.assertFalse(self.locked)
        np.testing.assert_allclose(self.behavior.visited_clusters, [[40, 0, 4, 30, 2, 2]])
        self.assertTrue(self.detect(tower, other))
        np.testing.assert_allclose(self.move(24), [24, 11, 4])

    def test_disappearing_goal_is_replaced_without_crediting_another(self):
        other = box(40, 12)
        self.assertTrue(self.detect(box(10, 0), other))
        np.testing.assert_allclose(self.move(0), [8, 0, 4])
        self.assertTrue(self.detect(other))
        self.assertEqual(len(self.behavior.target_voxel_clusters), 1)
        self.assertGreater(self.move(8)[0], 35)
        self.assertTrue(self.locked)
        self.assertEqual(self.behavior.visited_clusters, [])

    def test_no_stale_candidates_on_empty_or_rejected_updates(self):
        tower = box(10, 0)
        for data, targets in [(tower[:29], ['tower']), (tower[:0], ['tower']),
                              (tower, ['road']), (tower, [])]:
            with self.subTest(count=len(data), targets=targets):
                self.assertTrue(self.detect(tower))
                self.assertFalse(self.detect(data, targets=targets))
                self.assertEqual(self.behavior.target_voxel_clusters, {})
                self.assertEqual(self.behavior.unvisited_clusters, [])

    def test_visit_survives_empty_frame_and_small_detection_shift(self):
        self.assertTrue(self.detect(box(10, 0)))
        self.move(0)
        self.assertTrue(self.detect(box(10, 0)))
        self.move(8)
        self.assertFalse(self.detect())
        self.assertFalse(self.detect(box(10.5, 0)))
        self.assertTrue(self.detect(box(10.5, 0), box(30, 0)))
        np.testing.assert_allclose(self.move(8), [28, 0, 4])

    def test_arrival_and_revisit_thresholds(self):
        self.assertTrue(self.detect(box(10, 0)))
        np.testing.assert_allclose(self.move(0), [8, 0, 4])
        self.move(5)
        self.assertTrue(self.locked)
        self.assertEqual(self.behavior.visited_clusters, [])
        self.move(5.1)
        self.assertFalse(self.locked)
        self.assertEqual(len(self.behavior.visited_clusters), 1)
        # Two 2 m boxes with centers 12 m apart have a 10 m gap.
        self.assertFalse(self.detect(box(21.5, 0)))
        self.assertTrue(self.detect(box(22, 0)))

    def test_center_of_box_does_not_produce_invalid_waypoint(self):
        self.assertTrue(self.detect(box(10, 0)))
        np.testing.assert_allclose(self.move(10), [10, 0, 4])
        self.assertFalse(self.locked)
        self.assertFalse(self.detect(box(10, 0)))

    def test_overlapping_update_keeps_goal_until_external_unlock(self):
        self.assertTrue(self.detect(box(10, 0)))
        np.testing.assert_allclose(self.move(0), [8, 0, 4])
        self.assertTrue(self.detect(box(10.5, 0)))
        np.testing.assert_allclose(self.move(1), [8, 0, 4])
        self.locked = False
        np.testing.assert_allclose(self.move(1), [8.5, 0, 4])
        self.assertEqual(self.behavior.visited_clusters, [])
