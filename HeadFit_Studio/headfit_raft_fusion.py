"""Fuse observed RAFT-Stereo points using depth agreement across camera views."""

import numpy as np

from headfit_data import reduced_cloud
from headfit_raft import RAFT_VOXEL_MM


DEPTH_TOLERANCE_MM = 4.5
SUPPORT_VIEWS = 2
VIEW_OFFSETS_DEG = (8., 16., 25., 36.)


def view_baselines(poses, origin):
    rays = poses[:, :3, 3] - origin
    return np.arctan2(rays[:, 0], rays[:, 2])


def support_images(angles, index):
    delta = np.degrees((angles-angles[index]+np.pi) % (2*np.pi)-np.pi)
    selected = []
    for direction in (-1, 1):
        for desired in VIEW_OFFSETS_DEG:
            distance = np.abs(delta-direction*desired)
            eligible = (distance <= 4.) & (np.abs(delta) >= 5.)
            if selected:
                eligible &= np.min(np.abs(delta[:,None]-delta[selected]),axis=1) >= 5.
            choices = np.flatnonzero(eligible)
            if len(choices):
                selected.append(int(choices[np.argmin(distance[choices])]))
    return selected


def depth_residual(points, camera, depth, k):
    """Depth measured in the target view minus the projection's camera Z."""
    xyz = (points-camera[:3,3]) @ camera[:3,:3]
    z = xyz[:,2]
    image = xyz @ k.T
    xy = image[:,:2] / np.maximum(image[:,2:],1.)
    uv = np.floor(xy).astype(np.int32)
    h, w = depth.shape
    in_frame = (z>0.) & (uv[:,0]>=0) & (uv[:,0]<w-1) & (uv[:,1]>=0) & (uv[:,1]<h-1)
    indices = np.flatnonzero(in_frame)
    u,v = uv[indices].T
    fx,fy = (xy[indices]-uv[indices]).T
    d00,d10,d01,d11 = depth[v,u],depth[v,u+1],depth[v+1,u],depth[v+1,u+1]
    measured = (d00>0.) & (d10>0.) & (d01>0.) & (d11>0.)
    fitted = (d00*(1-fx)+d10*fx)*(1-fy)+(d01*(1-fx)+d11*fx)*fy
    return indices[measured], (fitted-z[indices])[measured]


def fuse_consistent(clouds, colors, depths, poses, k, origin, *, tolerance=DEPTH_TOLERANCE_MM,
                    support_views=SUPPORT_VIEWS):
    """Retain sample points seen at the same depth by multiple distinct views."""
    if len(depths) < 3:
        raise ValueError("RAFT-Stereo 깊이 검증에 사용할 서로 다른 시점이 부족합니다.")
    angles = view_baselines(poses, origin)
    intrinsics = np.broadcast_to(k, (len(depths),3,3))
    accepted, palette, scores = [], [], []
    progress = []
    for i, (xyz, rgb) in enumerate(zip(clouds,colors)):
        support = np.zeros(len(xyz), np.uint8)
        conflicts = np.zeros(len(xyz), np.uint8)
        neighbors = support_images(angles,i)
        for j in neighbors:
            indices, delta = depth_residual(xyz,poses[j],depths[j],intrinsics[j])
            support[indices] += np.abs(delta) <= tolerance
            # A nearer measured surface may occlude the point. A farther reading
            # contradicts a proposed point that would be visible in front of it.
            conflicts[indices] += delta > tolerance * 1.5
        keep = (support>=support_views) & (support>conflicts)
        if keep.any():
            accepted.append(xyz[keep])
            palette.append(rgb[keep])
            scores.append(2*support[keep].astype(np.int16)-conflicts[keep])
        progress.append((len(neighbors),int(keep.sum())))
    if not accepted:
        raise ValueError("여러 시점에서 일치하는 RAFT 표면점이 없습니다. 더 넓게 돌린 영상으로 다시 시도해 주세요.")
    xyz,rgb,score = np.vstack(accepted),np.vstack(palette),np.concatenate(scores)
    cells = np.floor(xyz / RAFT_VOXEL_MM).astype(np.int32)
    order = np.argsort(-score,kind="stable")
    _, first = np.unique(cells[order],axis=0,return_index=True)
    selected = order[first]
    points, rgb = reduced_cloud(xyz[selected],rgb[selected],RAFT_VOXEL_MM)
    return points, rgb, {
        "depth_tolerance_mm":tolerance, "minimum_other_views":support_views,
        "support_target_offsets_deg":list(VIEW_OFFSETS_DEG), "same_view_excluded":True,
        "considered_candidates":int(sum(map(len,clouds))),"agreed_candidates":len(xyz),
        "supported_source_views":int(sum(count>0 for _,count in progress)),
        "median_neighbor_count":float(np.median(np.asarray(progress)[:,0])),
    }
