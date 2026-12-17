import torch
from std_msgs.msg import Bool
from rayfronts.utils import compute_cos_sim
from rayfronts import geometry3d as g3d
import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path

class LvlmBehavior:
    def __init__(self, get_clock, publisher_dict, mapping_server_rosnode):
        self.get_clock = get_clock
        self.name = 'LVLM-guided'
        self.lvlm_trigger_pub = publisher_dict['lvlm_trigger']
        self.guiding_objects = []
        self.mapping_server_rosnode = mapping_server_rosnode

    def set_guiding_objects(self, objects_string: str):
        raw_objects = [o.strip().lower() for o in objects_string.split(",")]

        cleaned_objects = []
        seen = set()
        for obj in raw_objects:
            if obj.startswith("a "):
                obj = obj[2:]
            elif obj.startswith("an "):
                obj = obj[3:]
            elif obj.startswith("the "):
                obj = obj[4:]
            obj = obj.rstrip('.,').strip()
            if obj not in seen and obj != "":
                cleaned_objects.append(obj)
                seen.add(obj)
        self.guiding_objects = cleaned_objects
        print(f"[LvlmBehavior] Updated objects: {self.guiding_objects}")


    def condition_check(self, queries_labels, target_objects, queries_feats, mapper, publisher_dict, subscriber_dict):
        server = self.mapping_server_rosnode
        server.add_queries(self.guiding_objects)
        if not server._queries_labels or not server._queries_labels.get('text'):
            return False
        keep = set(target_objects) | set(server._background_objects) | set(self.guiding_objects)
        server.delete_queries([obj for obj in server._queries_labels['text'] if obj not in keep])

        # InternVL throttles requests and clears this trigger after each response.
        self.lvlm_trigger_pub.publish(Bool(data=True))
        if not self.guiding_objects:
            return False

        # Query updates can replace both the label list and the feature tensor.
        labels, features = server._queries_labels['text'], server._queries_feats
        rays = mapper.global_rays_feat
        if (not features or features.get('text') is None or rays is None
                or not len(rays) or mapper.global_rays_orig_angles is None):
            return False
        indices = [labels.index(obj) for obj in self.guiding_objects]
        aligned = mapper.encoder.align_spatial_features_with_language(
            rays.unsqueeze(-1).unsqueeze(-1))
        scores = compute_cos_sim(features['text'], aligned.reshape(len(rays), -1),
                                 softmax=True)
        self.indices = (scores[:, indices] > 0.9).any(dim=1).nonzero(as_tuple=True)[0]
        self.ray_orig_angles = mapper.global_rays_orig_angles
        return bool(self.indices.numel())

    def execute(self, mapper, point3d_dict, waypoint_locked, publisher_dict, subscriber_dict):
        path_publisher = publisher_dict['path']
        ray_orig = self.ray_orig_angles[:,:3]
        ray_angles = torch.deg2rad(self.ray_orig_angles[:,3:])
        ray_dir = torch.stack(g3d.spherical_to_cartesian(1,ray_angles[:,0],ray_angles[:,1]),dim=-1)
        fo = ray_orig[self.indices]
        fd = ray_dir[self.indices]

        mean_origin = torch.mean(fo, dim=0)
        mean_direction = torch.mean(fd, dim=0)

        origin_np = mean_origin.cpu().numpy()
        direction_np = mean_direction.cpu().numpy()
        origin = np.array([origin_np[2],-origin_np[0],-origin_np[1]])
        direction = np.array([direction_np[2], -direction_np[0], -direction_np[1]])

        magnitude = 5.0
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = "map"
        if np.linalg.norm(direction) < 1e-8:
            return False, None, None
        unit_dir = direction / np.linalg.norm(direction)
        target = origin + unit_dir * magnitude

        for factor in [0.0, 1.0]:  # 0% and 100% progress along direction
            pose = PoseStamped()
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.header.frame_id = "map"
            pose.pose.position.x = origin[0] * (1 - factor) + target[0] * factor
            pose.pose.position.y = origin[1] * (1 - factor) + target[1] * factor
            pose.pose.position.z = origin[2] * (1 - factor) + target[2] * factor
            pose.pose.orientation.w = 1.0  # No rotation
            path.poses.append(pose)

        path_publisher.publish(path)

        return waypoint_locked, None, None
