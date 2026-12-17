"""RAVEN's priority-ordered, persistent waypoint selection."""

from types import SimpleNamespace

import numpy as np

from rayfronts.behaviors.frontier_behavior import FrontierBehavior
from rayfronts.behaviors.lvlm_behavior import LvlmBehavior
from rayfronts.behaviors.ray_behavior import RayBehavior
from rayfronts.behaviors.voxel_behavior import VoxelBehavior


# Goal pose index and arrival radius in metres. Ray and frontier searches
# extend the path beyond their goal to specify the desired heading.
ARRIVAL = {
    'Voxel-based': (-1, 3.0),
    'Ray-based': (0, 4.0),
    'LVLM-guided': (-1, 4.0),
    'Frontier-based': (0, 5.0),
}


def xyz(pose):
    p = pose.pose.position
    return np.array([p.x, p.y, p.z])


def reached(mode, path, position):
    index, radius = ARRIVAL[mode]
    return np.linalg.norm(position - xyz(path.poses[index])) < radius


class BehaviorManager:
    def __init__(self, get_clock, publisher_dict, node, ray_threshold=0.95,
                 voxel_threshold=0.98, min_cluster=30):
        self.get_clock = get_clock
        self.voxel_behavior = VoxelBehavior(get_clock, voxel_threshold, min_cluster)
        self.ray_behavior = RayBehavior(get_clock, ray_threshold)
        self.frontier_behavior = FrontierBehavior(get_clock)
        self.lvlm_guided_behavior = LvlmBehavior(get_clock, publisher_dict, node)
        self.behaviors = [self.voxel_behavior, self.ray_behavior,
                          self.lvlm_guided_behavior, self.frontier_behavior]
        self.targets = ()
        self.owner = None
        self.path = None
        self.goal_cluster = None

    def _release(self, publishers):
        if self.owner is self.ray_behavior:
            self.ray_behavior.clear_filtered_rays(publishers['filtered_rays'])
        self.owner = None
        self.path = None
        self.goal_cluster = None

    def _publish(self, publishers):
        stamp = self.get_clock().now().to_msg()
        self.path.header.stamp = stamp
        for pose in self.path.poses:
            pose.header.stamp = stamp
        publishers['path'].publish(self.path)
        return self.owner.name

    def step(self, cur_pose, queries_labels, target_objects, queries_feats,
             mapper, publisher_dict, subscriber_dict):
        """Only a valid, higher-priority route can replace an unfinished goal."""
        targets = tuple(target_objects or ())
        if targets != self.targets:
            self._release(publisher_dict)
            self.targets = targets

        # Evaluate both semantic signals on every frame for live telemetry.
        # The held route is independent of indices in the latest map.
        args = (queries_labels, targets, queries_feats, mapper, publisher_dict, subscriber_dict)
        voxel = self.voxel_behavior
        ready = {voxel: voxel.condition_check(*args),
                 self.ray_behavior: self.ray_behavior.condition_check(*args)}

        if self.owner and reached(self.owner.name, self.path, cur_pose):
            if self.owner is voxel:
                voxel.visit_if_current(self.goal_cluster)
            self._release(publisher_dict)
            ready[voxel] = bool(voxel.unvisited_clusters)

        for behavior in self.behaviors:
            if behavior is self.owner:
                if behavior is voxel:
                    voxel.visualize_voxel_cluster_bbox(publisher_dict['voxel_bbox'])
                return self._publish(publisher_dict)

            if behavior is self.lvlm_guided_behavior and not targets:
                continue
            if behavior not in ready:
                ready[behavior] = behavior.condition_check(*args)
            if not ready[behavior]:
                continue

            # A high-scoring ray can still fail the forward projection test.
            # Capture the candidate before replacing or publishing any route.
            routes = []
            publishers = dict(publisher_dict, path=SimpleNamespace(publish=routes.append))
            points = {'cur_pose': cur_pose, 'target1': None, 'target2': None}
            behavior.execute(mapper, points, False, publishers, subscriber_dict)
            if not routes or not routes[-1].poses:
                continue
            path = routes[-1]
            if (not all(np.isfinite(xyz(p)).all() for p in path.poses)
                    or (behavior is not voxel and reached(behavior.name, path, cur_pose))):
                if behavior is self.ray_behavior:
                    behavior.clear_filtered_rays(publisher_dict['filtered_rays'])
                continue

            self._release(publisher_dict)
            self.owner, self.path = behavior, path
            if behavior is voxel:
                self.goal_cluster = voxel.locked_cluster
            return self._publish(publisher_dict)
        return 'Frontier-based'

    def status(self, mode):
        def score(value):
            return '--' if value is None else f'{value:.4f}'

        voxel, ray = self.voxel_behavior, self.ray_behavior
        return (f"{mode:16}  {', '.join(self.targets)}    voxel max {score(voxel.max_score)}"
                f"    ray max {score(ray.max_score)}    cluster {voxel.largest_cluster}/{voxel.min_cluster}")
