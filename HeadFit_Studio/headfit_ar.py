"""Place the edited helmet in its own calibrated recording."""

import argparse
import contextlib
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation, Slerp

from headfit_data import HERE, cv_read, cv_write, load_config, read_json, write_json
from headfit_stereo import rectification, rectified


def poses_at_frames(ids, poses, count, times=None):
    if len(ids) < 2 or np.any(np.diff(ids)<=0):
        raise ValueError("AR 합성에 사용할 정합 프레임이 부족합니다.")
    domain = np.arange(count,dtype=float) if times is None else np.asarray(times,float)
    if len(domain)!=count or np.any(np.diff(domain)<=0.):
        raise ValueError("원본 프레임 시간 정보가 올바르지 않습니다.")
    knots=domain[ids]
    q=np.clip(domain,knots[0],knots[-1])
    rotation=Slerp(knots,Rotation.from_matrix(poses[:,:3,:3]))(q).as_matrix()
    translation=np.column_stack([np.interp(q,knots,poses[:,axis,3]) for axis in range(3)])
    interpolated=np.repeat(np.eye(4)[None],count,axis=0)
    interpolated[:,:3,:3],interpolated[:,:3,3]=rotation,translation
    frame=np.arange(count)
    slot=np.searchsorted(ids,frame)
    lower,upper=ids[np.clip(slot-1,0,len(ids)-1)],ids[np.clip(slot,0,len(ids)-1)]
    gap=int(max(4,np.median(np.diff(ids))*2.8))
    observed=(frame==lower)|(frame==upper)
    usable=observed|((frame>=ids[0])&(frame<=ids[-1])&(upper-lower<=gap))
    return interpolated,usable


def registered_webcam_projection(meta, ids, poses, left_optical_poses):
    """Express fitted poses in the camera used by the displayed left image."""
    size,p1,p2,maps,display_rotation = rectification(
        meta["source"],meta["camera_size"],with_left_rotation=True)
    if left_optical_poses is not None:
        optical = left_optical_poses
        basis = "stored left optical pose per frame"
    else:
        # v3 saved poses in RAFT rectified axes. Its first paired optical
        # camera is the world frame, so that pose recovers the rig rectification.
        anchors = meta.get("pose_diagnostics",{}).get("paired_keyframes",[])
        anchor = np.flatnonzero(ids==anchors[0]) if anchors else []
        if len(anchor):
            raft_rotation = poses[anchor[0],:3,:3].T
            basis = "shared RAFT rectification recovered at the saved rig anchor"
        else:
            raft_rotation = display_rotation
            basis = "nominal rectification fallback; saved rig anchor unavailable"
        optical = poses.copy()
        optical[:,:3,:3] = poses[:,:3,:3] @ raft_rotation
    display_poses = optical.copy()
    display_poses[:,:3,:3] = optical[:,:3,:3] @ display_rotation.T
    return display_poses,p1[:,:3],(size,p2,maps),basis


def stereo_occlusion_depth(raft, left, right, p2, roi):
    from headfit_raft_registered import metric_depth

    sign = -np.sign(p2[0,3])
    disparity,reverse = raft.disparities(left,right,sign)
    z,valid = metric_depth(disparity,reverse,p2,raft.metadata["left_right_tolerance_px"])
    if sign<0:
        z,valid = z[:,::-1].copy(),valid[:,::-1].copy()
    return foreground_occlusion_depth(z,valid,roi)


def foreground_occlusion_depth(z,valid,roi):
    from headfit_raft_registered import foreground_mask

    foreground = foreground_mask(z,valid,roi)
    if not foreground.any():
        return np.zeros_like(z)
    # On hair and skin the reverse prediction can be missing while the
    # forward depth remains coherent. Admit it for visibility only when a
    # nearby stereo-confirmed sample supports the same surface.
    distance,near = distance_transform_edt(~foreground,return_indices=True)
    nearby_depth = z[tuple(near)]
    kernel = np.ones((3,3),np.uint8)
    jump = cv2.dilate(z,kernel)-cv2.erode(z,kernel)
    supported = (distance<=24)&(abs(z-nearby_depth)<=22.)&(jump<12.)
    # The shared compositor adds another 10 mm. The total stereo margin is
    # 30 mm so small disparity errors do not punch holes in the visible shell.
    return np.where(foreground|supported,z*.001+.020,0)


def remove_occlusion_speckles(frame, overlay, depth):
    visible = np.any(overlay!=frame,axis=2)
    count,labels,stats,_ = cv2.connectedComponentsWithStats(visible.astype(np.uint8))
    if count<=2:
        return overlay,0
    nearby = cv2.dilate((depth>0).astype(np.uint8),np.ones((11,11),np.uint8))>0
    areas=stats[:,cv2.CC_STAT_AREA]
    overlapping=np.bincount(labels[nearby],minlength=count)
    speckle = (areas < areas[1:].max()*.025)&(overlapping >= .8*areas)
    speckle[0] = False
    removed = speckle[labels]
    overlay[removed] = frame[removed]
    return overlay,int(removed.sum())


def webcam_frames(meta, stereo=None, raft=None, valid=None):
    source=Path(meta["source"])
    cap=cv2.VideoCapture(str(source/"left.avi"))
    if not cap.isOpened():
        raise ValueError("왼쪽 원본 AVI를 열 수 없습니다.")
    with contextlib.ExitStack() as stack:
        stack.callback(cap.release)
        if stereo is not None:
            size,p2,both = stereo
            right = cv2.VideoCapture(str(source/"right.avi"))
            stack.callback(right.release)
            if not right.isOpened():
                raise ValueError("AR 가림에 사용할 오른쪽 원본 AVI를 열 수 없습니다.")
            def correct(frame):
                return rectified(frame,size,both[0])
        elif meta.get("rectification")=="virtual":
            size=tuple(meta["size"])
            with np.load(source/"calibration.npz",allow_pickle=False) as cal:
                left_maps=cv2.initUndistortRectifyMap(cal["K1"],cal["D1"],None,np.array(meta["K"]),size,cv2.CV_32FC1)
            def correct(frame):
                return cv2.remap(frame,*left_maps,cv2.INTER_LINEAR)
        else:
            size,_,_,both=rectification(source,meta["camera_size"])
            def correct(frame):
                return rectified(frame,size,both[0])
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        yield fps
        for index in range(meta["frame_count"]):
            ok,frame=cap.read()
            if not ok:
                raise ValueError(f"{index}번 웹캠 원본 프레임을 읽지 못했습니다.")
            left = correct(frame)
            depth = None
            if stereo is not None:
                if not valid[index]:
                    if not right.grab():
                        raise ValueError(f"{index}번 오른쪽 원본 프레임을 읽지 못했습니다.")
                else:
                    ok,other = right.read()
                    if not ok:
                        raise ValueError(f"{index}번 오른쪽 원본 프레임을 읽지 못했습니다.")
                    depth = stereo_occlusion_depth(raft,left,rectified(other,size,both[1]),p2,meta["region"])
            yield left,depth


def depth_frames(meta):
    source=Path(meta["rgbd_directory"])
    stamps=np.asarray(meta["timestamps_ms"])
    yield float((len(stamps)-1)*1000/(stamps[-1]-stamps[0]))
    for index in range(meta["frame_count"]):
        frame=cv_read(source/f"color_{index:04d}.jpg")
        depth=cv_read(source/f"depth_{index:04d}.png",cv2.IMREAD_UNCHANGED)*meta["depth_scale"]
        yield frame,depth


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("reconstruction",type=Path)
    parser.add_argument("mesh",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("renderer",type=Path)
    parser.add_argument("--raft-root",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.renderer))
    from ar_video import VideoOutput, composite, label, verify_video

    meta=read_json(args.reconstruction/"reconstruction.json")
    with np.load(args.reconstruction/meta["trajectory"],allow_pickle=False) as pose_data:
        ids,poses,transform=(pose_data[k] for k in ("ids","poses","cad_to_world"))
        optical_poses=pose_data.get("left_optical_poses")
    with np.load(args.mesh,allow_pickle=False) as mesh:
        points=(mesh["vertices"]@transform[:3,:3].T+transform[:3,3])
        normals=mesh["normals"]@transform[:3,:3].T
        normals/=np.maximum(1.e-8,np.linalg.norm(normals,axis=1,keepdims=True))
        faces=mesh["faces"]
    k=np.asarray(meta["K"])
    stereo,raft=None,None
    basis="saved reconstruction camera"
    if meta["mode"]=="webcam" and meta.get("per_view_intrinsics"):
        poses,k,stereo,basis = registered_webcam_projection(meta,ids,poses,optical_poses)
        from headfit_raft import RaftStereo
        config_path=HERE/"headfit_config.json"
        config=load_config(config_path) if config_path.is_file() else {}
        if config.get("torch_packages"):
            os.environ.setdefault("HEADFIT_TORCH_PACKAGES",config["torch_packages"])
        raft=RaftStereo(args.raft_root or config.get("raft_root"))
    if meta["pose_units"]=="mm":
        points/=1000.
        poses=poses.copy()
        poses[:,:3,3]/=1000.
    count=meta["frame_count"]
    poses,valid=poses_at_frames(ids,poses,count,meta.get("timestamps_ms"))
    w,h=meta["size"]
    camera={"fx":k[0,0],"fy":k[1,1],"cx":k[0,2],"cy":k[1,2]}
    geometry=[(points,faces,normals,np.array([.15,.76,.62]))]
    args.output.mkdir(parents=True,exist_ok=True)
    stream=depth_frames(meta) if meta["mode"]=="depth" else webcam_frames(meta,stereo,raft,valid)
    path=args.output/"helmet_AR.mp4"
    rendered,visible,occluded=0,0,0
    removed_speckles=0
    preview=False
    with contextlib.closing(stream):
        fps=next(stream)
        if not 1.<=fps<=120.:
            raise ValueError("원본 영상의 프레임 속도를 확인해 주세요.")
        writer=VideoOutput(path,w,h,fps)
        try:
            no_depth=np.zeros((h,w),dtype=float)
            for i,(frame,depth) in enumerate(stream):
                if valid[i]:
                    original=frame
                    frame,info=composite(original,no_depth if depth is None else depth,poses[i],geometry,camera)
                    removed=0
                    if stereo is not None:
                        frame,removed=remove_occlusion_speckles(original,frame,depth)
                        removed_speckles+=removed
                    rendered+=info["rendered_pixels"]>0
                    visible+=info["visible_pixels"]>removed
                    occluded+=info["depth_occluded_pixels"]
                    if not preview and info["visible_pixels"]-removed>100:
                        cv_write(args.output/"preview.jpg",frame)
                        preview=True
                    caption=("HeadFit | RAFT-Stereo occlusion" if stereo is not None else
                             "HeadFit | RGB-D occlusion" if depth is not None else "HeadFit | stereo tracking")
                else:
                    caption="HeadFit | pose unavailable"
                writer.write(frame if stereo is not None and valid[i] else label(frame,caption))
                if i%30==0:
                    print(f"AR 합성 {i+1}/{count} · 실제 표시 {visible}프레임",flush=True)
        finally:
            writer.close()
    if visible<max(2,count*.03):
        raise ValueError("촬영 프레임에서 헬멧이 충분히 투영되지 않았습니다. 자세와 편집 좌표를 확인하세요.")
    verification=verify_video(path,count,fps)
    occlusion = "estimated RAFT-Stereo" if stereo is not None else (
        "measured RGB-D" if meta["mode"]=="depth" else "unavailable")
    write_json(args.output/"ar.json",{"file":path.name,"verification":verification,"visible_frames":visible,
        "tracked_or_interpolated":int(valid.sum()),"rendered_frames":rendered,
        "occluded_pixels":occluded,"occlusion":occlusion,"removed_speckle_pixels":removed_speckles,
        "projection_K":k.tolist(),"pose_basis":basis,"stereo_occlusion_margin_mm":30 if stereo is not None else None})
    print(f"AR 완료 · {visible}/{count}프레임에 헬멧 표시",flush=True)


if __name__=="__main__":
    main()
