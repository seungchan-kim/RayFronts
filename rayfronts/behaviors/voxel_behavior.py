import logging

import numpy as np
import scipy.ndimage
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from rayfronts.utils import compute_cos_sim

logger = logging.getLogger(__name__)


class VoxelBehavior:
    def __init__(self, get_clock, threshold=0.98, min_cluster=30):
        self.get_clock = get_clock
        self.name = 'Voxel-based'
        self.threshold = threshold
        self.min_cluster = min_cluster
        self.max_score = None
        self.largest_cluster = 0
        self.target_voxel_clusters = {}
        self.target_objects = None
        self._locked_cluster = None
        self.visited_clusters = []
        self.unvisited_clusters = []
        self.prev_voxel_cluster_ids = 0

    def condition_check(self, queries_labels, target_objects, queries_feats, mapper, publisher_dict, subscriber_dict):
        # Component IDs are local to one labeling pass. Always replace the full
        # candidate set, even when the current query produces no detections.
        targets = frozenset(target_objects or ())
        if targets != self.target_objects:
            self._locked_cluster = None
            self.target_objects = targets
        self.target_voxel_clusters = self._detect_clusters(
            queries_labels, target_objects, queries_feats, mapper)
        self._refresh_unvisited()

        # Keep the original box attached to the waypoint while it still
        # overlaps a current detection, regardless of IDs or distance ranking.
        if self._locked_cluster is not None:
            locked = self._locked_cluster
            if not any(self.cuboid_distance(locked[:3], locked[3:], box[:3], box[3:]) == 0
                       for _, box in self.unvisited_clusters):
                self._locked_cluster = None
        return bool(self.unvisited_clusters)

    def _detect_clusters(self, queries_labels, target_objects, queries_feats, mapper):
        self.max_score = None
        self.largest_cluster = 0
        if (not target_objects or not queries_labels or not queries_labels.get('text')
                or not queries_feats or queries_feats.get('text') is None):
            return {}

        vox_feat = mapper.global_vox_feat
        if vox_feat is None or vox_feat.shape[0] == 0:
            return {}

        labels = queries_labels['text']
        label_indices = [labels.index(target) for target in target_objects]
        aligned = mapper.encoder.align_spatial_features_with_language(
            vox_feat.unsqueeze(-1).unsqueeze(-1))
        scores = compute_cos_sim(queries_feats['text'], aligned.reshape(len(vox_feat), -1),
                                 softmax=True)
        relevant = scores[:, label_indices]
        self.max_score = relevant.max().item()
        mask = (relevant > self.threshold).any(dim=1)
        filtered_vox = mapper.global_vox_xyz[mask].round(decimals=3)
        if filtered_vox.numel() == 0:
            return {}

        vox_size = mapper.vox_size
        min_coords = filtered_vox.min(dim=0).values
        coords = ((filtered_vox - min_coords) / vox_size).round().long().cpu().numpy()
        origin = min_coords.cpu().numpy()
        occupancy = np.zeros(coords.max(axis=0) + 1, dtype=np.uint8)
        occupancy[tuple(coords.T)] = 1
        labeled, num_components = scipy.ndimage.label(
            occupancy, structure=np.ones((3, 3, 3), dtype=np.uint8))
        label_ids = labeled[tuple(coords.T)]
        clusters = {}
        for label in range(1, num_components + 1):
            points = coords[label_ids == label]
            self.largest_cluster = max(self.largest_cluster, len(points))
            if len(points) < self.min_cluster:
                continue
            min_world = points.min(axis=0) * vox_size + origin
            max_world = (points.max(axis=0) + 1) * vox_size + origin
            x, y, z = (min_world + max_world) / 2
            sx, sy, sz = max_world - min_world
            # Convert mapper coordinates (right, down, forward) to the map frame.
            clusters[len(clusters)] = np.array([z, -x, -y, sz, sx, sy])
        return clusters

    def _refresh_unvisited(self):
        self.unvisited_clusters = [
            (idx, box) for idx, box in self.target_voxel_clusters.items()
            if not self.is_near_visited(box[:3], box[3:], self.visited_clusters)
        ]

    @property
    def locked_cluster(self):
        return None if self._locked_cluster is None else self._locked_cluster.copy()

    def visit_if_current(self, box):
        """Credit the original goal only if its detection still exists at arrival."""
        self._locked_cluster = None
        if box is None or not any(
                self.cuboid_distance(box[:3], box[3:], current[:3], current[3:]) == 0
                for _, current in self.unvisited_clusters):
            return
        self.visited_clusters.append(box)
        self._refresh_unvisited()
        logger.info("Visited voxel cluster at %s, total visited: %d",
                    box[:3], len(self.visited_clusters))

    def execute(self, mapper, point3d_dict, waypoint_locked, publisher_dict, subscriber_dict):
        self.visualize_voxel_cluster_bbox(publisher_dict['voxel_bbox'])
        if not self.unvisited_clusters:
            self._locked_cluster = None
            return False, None, None

        cur_pose_np = point3d_dict['cur_pose']
        target_waypoint2 = point3d_dict['target2']
        if not waypoint_locked or self._locked_cluster is None or target_waypoint2 is None:
            _, cluster = min(self.unvisited_clusters,
                             key=lambda item: np.linalg.norm(cur_pose_np - item[1][:3]))
            self._locked_cluster = cluster.copy()
            target_waypoint2 = self._approach_waypoint(cluster, cur_pose_np)

        target_waypoint1 = 0.2 * cur_pose_np + 0.8 * target_waypoint2
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = 'map'
        for waypoint in (target_waypoint1, target_waypoint2):
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, waypoint)
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)
        publisher_dict['path'].publish(path)

        if np.linalg.norm(cur_pose_np - target_waypoint2) < 3.0:
            self.visit_if_current(self._locked_cluster)

        return self._locked_cluster is not None, target_waypoint1, target_waypoint2

    @staticmethod
    def _approach_waypoint(cluster, position):
        """Stop one meter before the box along the ray toward its center."""
        center = cluster[:3]
        half_sizes = cluster[3:] / 2.0
        direction = center - position
        distance = np.linalg.norm(direction)
        if distance == 0:
            return position.copy()

        # Intersect the center ray with the near face (exit face if inside).
        scale = np.max(np.abs(direction) / half_sizes)
        surface = center - direction / scale if scale > 1 else center + direction / scale
        return surface - direction / distance

    def visualize_voxel_cluster_bbox(self, voxel_bbox_publisher):
        self.clear_voxel_clusters(voxel_bbox_publisher)
        marker_array = MarkerArray()
        now = self.get_clock().now().to_msg()
        j = 0
        for cluster_id, center_size_list in self.unvisited_clusters:
            cx = center_size_list[0]
            cy = center_size_list[1]
            cz = center_size_list[2]
            sx = center_size_list[3]
            sy = center_size_list[4]
            sz = center_size_list[5]
            marker = Marker()
            marker.header.frame_id = 'map'
            marker.header.stamp = now
            marker.ns = 'ccl_boxes'
            marker.id = j
            marker.type = Marker.CUBE
            marker.action = Marker.ADD
            marker.pose.position.x = cx
            marker.pose.position.y = cy
            marker.pose.position.z = cz
            marker.scale.x = sx
            marker.scale.y = sy
            marker.scale.z = sz
            marker.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=0.2)
            marker.lifetime.sec = 1
            marker_array.markers.append(marker)
            j += 1
        self.prev_voxel_cluster_ids = j
        voxel_bbox_publisher.publish(marker_array)
    
    def is_near_visited(self, center, size, visited_clusters, threshold=10.0):
        return any(self.cuboid_distance(center, size, np.array(visited[:3]), np.array(visited[3:6])) < threshold for visited in visited_clusters)

    def cuboid_distance(self, center_a, size_a, center_b, size_b):
        half_a = size_a / 2.0
        half_b = size_b / 2.0
        dx = max(abs(center_a[0] - center_b[0]) - (half_a[0] + half_b[0]), 0)
        dy = max(abs(center_a[1] - center_b[1]) - (half_a[1] + half_b[1]), 0)
        dz = max(abs(center_a[2] - center_b[2]) - (half_a[2] + half_b[2]), 0)
        return np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    
    def clear_voxel_clusters(self, voxel_bbox_publisher):
        if self.prev_voxel_cluster_ids > 0:
            clear_marker_array = MarkerArray()
            for i in range(self.prev_voxel_cluster_ids):
                clear_marker = Marker()
                clear_marker.header.frame_id = 'map'
                clear_marker.header.stamp = self.get_clock().now().to_msg()
                clear_marker.ns = 'ccl_boxes'
                clear_marker.id = i
                clear_marker.action = Marker.DELETE
                clear_marker_array.markers.append(clear_marker)
            voxel_bbox_publisher.publish(clear_marker_array)

    def min_distance_to_cuboid(self, cluster, cur_pose_np):
        cx,cy,cz, sx,sy,sz = cluster
        px, py, pz = cur_pose_np

        min_x, max_x = cx - sx / 2.0, cx + sx / 2.0
        min_y, max_y = cy - sy / 2.0, cy + sy / 2.0
        min_z, max_z = cz - sz / 2.0, cz + sz / 2.0

        closest_x = np.clip(px, min_x, max_x)
        closest_y = np.clip(py, min_y, max_y)
        closest_z = np.clip(pz, min_z, max_z)

        return np.linalg.norm([px - closest_x, py - closest_y, pz - closest_z])

