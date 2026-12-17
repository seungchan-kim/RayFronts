"""Exercise the native ROS waypoint selector with small CPU maps."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from rclpy.clock import Clock
import torch

from rayfronts.behavior_manager import BehaviorManager
from rayfronts.behaviors import ray_behavior, voxel_behavior
from rayfronts import geometry3d


class BehaviorManagerTest(unittest.TestCase):
    def setUp(self):
        self.pub = {key: Mock() for key in
                    ('path', 'voxel_bbox', 'filtered_rays', 'lvlm_trigger', 'viewpoint')}
        self.server = Mock(_queries_labels={'text': ['truck', 'road']},
                           _queries_feats={'text': torch.eye(2)},
                           _background_objects=['road'])
        clock = Clock()
        self.manager = BehaviorManager(lambda: clock, self.pub, self.server,
                                       ray_threshold=0.60, voxel_threshold=0.70, min_cluster=5)
        self.mapper = SimpleNamespace(
            encoder=SimpleNamespace(align_spatial_features_with_language=lambda x: x),
            vox_size=0.5, global_vox_feat=None, frontiers=None,
            global_rays_feat=torch.tensor([[1., 0.], [1., 0.]]),
            global_rays_orig_angles=torch.tensor([[0., 0., -8., 0., 0.],
                                                  [0., 0., 10., 0., 0.]]))

    def step(self, x=0., targets=('truck',)):
        return self.manager.step(
            np.array([x, 0., 0.]), self.server._queries_labels, targets,
            self.server._queries_feats, self.mapper, self.pub, {})

    def voxels(self, offsets):
        self.mapper.global_vox_xyz = torch.tensor([[0., 0., 18 + n * 0.5] for n in offsets])
        self.mapper.global_vox_feat = torch.tensor([[1., 0.]]).repeat(len(offsets), 1)

    def test_ray_filter_and_lock_follow_forward_origin_despite_score_loss(self):
        self.assertEqual(self.step(), 'Ray-based')
        goal = self.manager.path
        self.assertEqual([p.pose.position.x for p in goal.poses], [16., 22.])
        self.mapper.global_rays_feat = self.mapper.global_rays_feat.flip(1)
        self.assertEqual(self.step(4.), 'Ray-based')
        self.assertIn('ray max 0.0000', self.manager.status('Ray-based'))
        self.mapper.global_rays_feat = None
        self.assertEqual(self.step(8.), 'Ray-based')
        self.assertIn('ray max --', self.manager.status('Ray-based'))
        self.assertIs(self.pub['path'].publish.call_args.args[0], goal)
        self.assertEqual(self.step(16.), 'Frontier-based')
        self.assertIsNone(self.manager.owner)

    def test_thresholds_and_largest_connected_component(self):
        self.voxels(range(5))
        with patch.object(voxel_behavior, 'compute_cos_sim',
                          return_value=torch.tensor([[0.71, 0.29]] * 4 + [[0.70, 0.30]])):
            with patch.object(ray_behavior, 'compute_cos_sim',
                              return_value=torch.tensor([[0.60, 0.40]] * 2)):
                self.assertEqual(self.step(), 'Frontier-based')
                self.assertIn('cluster 4/5', self.manager.status('Frontier-based'))
        self.voxels([0, 1, 2, 3, 6, 7, 8])
        with patch.object(ray_behavior, 'compute_cos_sim',
                          return_value=torch.tensor([[0.61, 0.39]] * 2)):
            self.assertEqual(self.step(), 'Ray-based')
        self.assertEqual(self.manager.voxel_behavior.largest_cluster, 4)
        self.voxels(range(5))
        with patch.object(voxel_behavior, 'compute_cos_sim',
                          return_value=torch.tensor([[0.71, 0.29]] * 5)):
            self.assertEqual(self.step(), 'Voxel-based')

    def test_missing_voxel_does_not_cancel_route_or_credit_visit(self):
        self.voxels(range(5))
        self.assertEqual(self.step(), 'Voxel-based')
        self.mapper.global_vox_feat = None
        self.assertEqual(self.step(5.), 'Voxel-based')
        self.assertEqual(self.manager.voxel_behavior.largest_cluster, 0)
        self.step(17.)
        self.assertIsNone(self.manager.owner)
        self.assertEqual(self.manager.voxel_behavior.visited_clusters, [])

    def test_reappearing_voxel_credits_original_goal_once(self):
        self.voxels(range(5))
        self.step()
        self.mapper.global_vox_feat = None
        self.step(5.)
        self.voxels(range(1, 6))
        self.step(17.)
        self.step(17.)
        self.assertEqual(len(self.manager.voxel_behavior.visited_clusters), 1)

    def test_target_change_releases_route(self):
        self.assertEqual(self.step(), 'Ray-based')
        self.assertEqual(self.step(targets=()), 'Frontier-based')
        self.assertIsNone(self.manager.path)

    def test_frontier_then_lvlm_then_valid_ray(self):
        self.mapper.frontiers = torch.tensor([[0., -3., x] for x in (25., 26., 27.)])
        self.mapper.global_rays_feat = torch.tensor([[0., 1.], [0., 1.]])
        self.assertEqual(self.step(), 'Frontier-based')
        self.assertIs(self.manager.owner, self.manager.frontier_behavior)
        self.mapper.frontiers = None
        self.assertEqual(self.step(), 'Frontier-based')
        self.assertIs(self.manager.owner, self.manager.frontier_behavior)
        self.manager.lvlm_guided_behavior.set_guiding_objects('the road sign')

        def add_guidance(objects):
            self.server._queries_labels = {'text': ['truck', 'road', 'road sign']}
            self.server._queries_feats = {'text': torch.tensor([[1., 0.], [0., -1.], [0., 1.]])}

        self.server.add_queries.side_effect = add_guidance
        self.assertEqual(self.step(), 'LVLM-guided')
        self.mapper.global_rays_feat = torch.tensor([[1., 0.], [0., -1.]])
        self.assertEqual(self.step(), 'LVLM-guided')  # Only a backward ray.
        self.mapper.global_rays_feat[1] = torch.tensor([1., 0.])
        self.assertEqual(self.step(), 'Ray-based')


class RayAggregationTest(unittest.TestCase):
    def test_initial_and_incremental_bins_apply_weights_once(self):
        rays = torch.tensor([[1., 2., 3., 20., 40.], [1., 2., 3., 21., 41.],
                             [1., 2., 3., 40., 40.]])
        features = torch.tensor([[1., 0., 0.125], [0., 1., 0.375], [1., 1., 0.5]])
        original = features.clone()
        bins, pooled = geometry3d.bin_rays(
            rays, 0.5, 20, feat=features, aggregation='weighted_mean')
        torch.testing.assert_close(features, original)
        torch.testing.assert_close(bins, rays[[0, 2]])
        torch.testing.assert_close(pooled, torch.tensor([[0.25, 0.75, 0.5], [1., 1., 0.5]]))
        _, updated = geometry3d.add_weighted_binned_rays(
            bins, pooled, rays[:1], torch.tensor([[1., 0., 0.5]]), 0.5, 20)
        torch.testing.assert_close(updated, torch.tensor([[0.625, 0.375, 1.], [1., 1., 0.5]]))
