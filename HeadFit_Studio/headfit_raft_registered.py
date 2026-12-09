"""Rectify each measured stereo pair, then fuse observed points in one scene frame."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from headfit_data import auto_region, cad_frame, finish_run, read_json
from headfit_raft import RaftStereo, frame_voxels
from headfit_raft_fusion import fuse_consistent
from headfit_raft_head_pose import head_poses, tracking_image
from headfit_raft_poses import first_virtual_left, interpolate_poses, pose_model, video_pairs, virtual_cameras


def pair_geometry(left_pose, right_pose, k, size, calibration):
    """The relative pose maps the left exposure's coordinates to the right exposure."""
    relative = np.linalg.inv(right_pose) @ left_pose
    rotations = relative[:3,:3]
    translation = relative[:3,3].reshape(3,1)
    r1,r2,p1,p2,q,*_ = cv2.stereoRectify(k,None,k,None,size,rotations,translation,
                                            flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    if abs(p2[1,3]) > 1e-6:
        raise ValueError("RAFT-Stereo에는 수평 기선으로 정류된 영상이 필요합니다.")
    maps = [cv2.initUndistortRectifyMap(calibration[f"K{i}"],calibration[f"D{i}"],r,p,size,cv2.CV_16SC2)
            for i,r,p in ((1,r1,p1),(2,r2,p2))]
    rectified_to_world = left_pose.copy()
    rectified_to_world[:3,:3] = left_pose[:3,:3] @ r1.T
    return maps,p1,p2,q,rectified_to_world


def metric_depth(forward, reverse, p2, tolerance):
    rows,cols = np.indices(forward.shape,dtype=np.float32)
    right_x = cols-forward
    sampled = cv2.remap(reverse,right_x,rows,cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT,borderValue=np.nan)
    z = abs(p2[0,3])/np.maximum(forward,.001)
    valid = (right_x>=0)&(right_x<forward.shape[1]-1)&(forward>3)&(abs(forward-sampled)<tolerance)
    return z,valid


def foreground_mask(depth, valid, roi):
    """Track the near connected component in an expanded head search region."""
    h,w = depth.shape
    left,top,right,bottom = roi
    x0,x1 = np.rint(np.clip([left-.19,right+.20],0,1)*w).astype(int)
    y0,y1 = np.rint(np.clip([top-.10,bottom+.08],0,1)*h).astype(int)
    region = np.s_[y0:y1,x0:x1]
    z = depth[region]
    eligible = valid[region] & (z>195.) & (z<770.)
    millimeters = z[eligible]
    if len(millimeters)<100:
        return np.zeros_like(valid)
    # Estimate the near depth from a substantial group, with no global fixed
    # head center or radius. Thin stereo remnants cannot anchor the mask.
    near = np.percentile(millimeters,15)
    fg = eligible & (z>near-55) & (z<near+122)
    neigh = cv2.morphologyEx(fg.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(neigh)
    mask = np.zeros_like(valid)
    if count>1:
        major = 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        mask[region] = (labels==major) & fg
    return mask


def gather_samples(depth, left, k, pose):
    row,col = np.nonzero(depth[::2,::2]>0)
    row,col = row*2,col*2
    z = depth[row,col]
    camera = np.c_[(col-k[0,2])*z/k[0,0],(row-k[1,2])*z/k[1,1],z]
    world = camera @ pose[:3,:3].T + pose[:3,3]
    return frame_voxels(world,left[row,col,::-1])


def sample_view(raft, left, right, p1, p2, roi, pose, *, sgbm=False):
    sign = -np.sign(p2[0,3])
    disparity, reverse = raft.disparities(left,right,sign)
    metric,valid = metric_depth(disparity,reverse,p2,raft.metadata["left_right_tolerance_px"])
    def camera_order(value):
        return value if sign>0 else np.ascontiguousarray(value[:,::-1])
    disparity,metric,valid = (camera_order(value) for value in (disparity,metric,valid))
    mask = foreground_mask(metric,valid,roi)
    depth = np.where(mask,metric,0).astype(np.float32)
    points,colors = gather_samples(depth,left,p1[:,:3],pose)
    record = {"points":points,"colors":colors,"depth":depth,"mask":mask,"disparity":disparity}
    if sgbm:
        pair = [cv2.cvtColor(image if sign>0 else cv2.flip(image,1),cv2.COLOR_BGR2GRAY)
                for image in (left,right)]
        limit = int(np.ceil(abs(p2[0,3])/195/16))*16
        matcher = cv2.StereoSGBM_create(numDisparities=limit,blockSize=5,P1=200,P2=800,
                        uniquenessRatio=9,speckleWindowSize=48,speckleRange=2,
                        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        d = matcher.compute(*pair).astype(np.float32)/16
        dr = cv2.flip(matcher.compute(cv2.flip(pair[1],1),cv2.flip(pair[0],1)),1).astype(np.float32)/16
        z,ok = metric_depth(d,dr,p2,2.)
        z,ok = camera_order(z),camera_order(ok)
        record["sgbm"] = np.where(mask & ok &(z>195)&(z<770),z,0).astype(np.float32)
        record["sgbm_disparity"] = camera_order(d)
    return record


def reconstruct_registered(source, output, rectangle, back, *, raft_root=None, raft_cache=False, scene=None):
    source,output = Path(source),Path(output)
    source_info = read_json(source/"recording.json")
    if not source_info.get("complete"):
        raise ValueError("완료된 좌우 녹화 폴더를 선택하세요.")
    cv2.setNumThreads(4)
    cv2.setRNGSeed(20455)
    output.mkdir(parents=True,exist_ok=True)
    raw_size = source_info["image_size"]
    size,k,virtual_maps,baseline,calibration = virtual_cameras(source,raw_size)
    if rectangle is None:
        rectangle = auto_region(first_virtual_left(source,source_info,virtual_maps))
    roi = np.asarray(rectangle,dtype=float)
    total = int(source_info["frames_per_video"])
    if scene is None:
        with TemporaryDirectory(prefix="raft_pose_",dir=output) as temp:
            scene = pose_model(source,Path(temp),source_info,roi)
    left,right,pose_details = scene
    left_direct,right_direct = set(left),set(right)
    left,right = interpolate_poses(left,total),interpolate_poses(right,total)
    candidates = sorted(left.keys()&right.keys())
    usable = [i for i in candidates if .65*baseline<=np.linalg.norm(left[i][:3,3]-right[i][:3,3])<=1.35*baseline]
    if len(usable)<8:
        raise ValueError("유효한 스테레오 자세가 8프레임보다 적습니다.")
    net = RaftStereo(raft_root)
    clouds,colors,depths,poses,intrinsics,ids,diagnostics = [],[],[],[],[],[],[]
    tracking = []
    stereo_depths = []
    chosen = {0,48,96,128,160}
    if raft_cache:
        (output/"pairs").mkdir(exist_ok=True)
    for i,pair in video_pairs(source,source_info["files"],usable):
        maps,p1,p2,q,pose = pair_geometry(left[i],right[i],k,size,calibration)
        if not np.isfinite(p1).all() or p1[0,0]<250 or p1[0,0]>850:
            continue
        a,b = [cv2.remap(image,*mp,cv2.INTER_LINEAR) for image,mp in zip(pair,maps)]
        view = sample_view(net,a,b,p1,p2,roi,pose,sgbm=raft_cache)
        if len(view["points"])<60:
            continue
        clouds.append(view["points"])
        colors.append(view["colors"])
        depths.append(view["depth"])
        poses.append(pose)
        intrinsics.append(p1[:,:3])
        ids.append(i)
        tracking.append(tracking_image(a))
        diagnostics.append({"id":i,"valid_head_pixels":int(np.count_nonzero(view["depth"])),
                            "effective_baseline_mm":float(abs(p2[0,3]/p2[0,0])),
                            "interpolated_pose":i not in (left_direct&right_direct)})
        if raft_cache:
            stereo_depths.append(view["sgbm"])
            if i in chosen:
                np.savez_compressed(output/"pairs"/f"frame_{i:03d}.npz",left=a,right=b,
                                    raft_depth=view["depth"],raft_disparity=view["disparity"],
                                    sgbm_depth=view["sgbm"],sgbm_disparity=view["sgbm_disparity"],
                                    mask=view["mask"],p1=p1,p2=p2,q=q,pose=pose)
        if len(ids)%20==0:
            print(f"RAFT-Stereo · {len(ids)} 유효 깊이 · {i+1}/{total} 프레임",flush=True)
    if len(ids)<8:
        raise ValueError("RAFT-Stereo 유효 깊이 프레임이 부족합니다.")
    scene_poses,intrinsics = np.stack(poses),np.stack(intrinsics)
    print("두상 대응점으로 카메라 위치 정합 중",flush=True)
    fit,include,head_fit = head_poses(tracking,depths,intrinsics,scene_poses,ids)
    poses,intrinsics = fit[include],intrinsics[include]
    clouds = [x+new[:3,3]-old[:3,3] for x,new,old,accepted in zip(clouds,fit,scene_poses,include) if accepted]
    colors = [x for x,accepted in zip(colors,include) if accepted]
    depths = [x for x,accepted in zip(depths,include) if accepted]
    ids = [i for i,accepted in zip(ids,include) if accepted]
    print("RAFT-Stereo · 가림 판정과 여러 시점 깊이 일치 검사 중",flush=True)
    origin = np.median(np.vstack(clouds),axis=0)
    points,rgb,fusion = fuse_consistent(clouds,colors,depths,poses,intrinsics,origin,tolerance=5.,support_views=2)
    cad,transform = cad_frame(points,back=back)
    left_optical_poses = poses.copy()
    left_optical_poses[:,:3,:3] = np.stack([left[i][:3,:3] for i in ids])
    if raft_cache:
        np.savez_compressed(output/"raft_views.npz",ids=ids,poses=poses,scene_poses=scene_poses[include],
                            K=intrinsics,origin=origin,
                            left_ids=sorted(left),left_poses=np.stack([left[i] for i in sorted(left)]),
                            depth=np.stack(depths),sgbm_depth=np.stack(stereo_depths)[include],
                            points=np.vstack(clouds),rgb=np.vstack(colors),cad_to_world=transform,
                            offsets=np.r_[0,np.cumsum([len(x) for x in clouds])])
    finish_run(output,cad,rgb,transform,poses,ids,{"mode":"webcam","source":str(source.resolve()),
                "camera_size":list(raw_size),"size":list(size),"frame_count":total,"region":roi.tolist(),
                "pipeline_id":"raft_stereo_registered_v3","webcam_method":"raft","pose_units":"mm",
                "K":k.tolist(),"per_view_intrinsics":True,"back":back,
                "method":"Stereo epipolar refinement, head correspondence graph and RAFT view consistency",
                "raft":{**net.metadata,"fusion":fusion,"dense_frame_ids":ids},
                "pose_method":"Stereo rig bundle adjustment for rotation and calibrated head correspondences for translation",
                "pose_diagnostics":pose_details,"head_pose_diagnostics":head_fit,"view_diagnostics":diagnostics},
                left_optical_poses=left_optical_poses)
