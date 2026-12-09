"""Metric webcam reconstruction from stereo geometry and temporal SIFT."""

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from headfit_data import auto_region, cad_frame, finish_run, head_mask, read_json, reduced_cloud
from headfit_multiview import FeatureTracks, collect_tracks
from headfit_reference import reference_manifest, restore_reference, uses_reference


def rectification(path, camera_size, *, with_left_rotation=False):
    with np.load(Path(path) / "calibration.npz", allow_pickle=False) as saved:
        cal = {key: saved[key] for key in saved.files}
    saved_size = tuple(cal["image_size"].tolist())
    camera_size = camera_size or saved_size
    if saved_size != tuple(camera_size):
        raise ValueError("웹캠 영상 해상도와 보정 해상도가 다릅니다.")
    if not 35 <= np.linalg.norm(cal["T"]) <= 250:
        raise ValueError("웹캠 보정 파일의 기선 단위(mm)를 확인해 주세요.")
    scale = min(1., 960 / camera_size[0])
    size = tuple(int(round(v*scale)) for v in camera_size)
    resize = np.diag([size[0]/camera_size[0], size[1]/camera_size[1], 1.])
    k1, k2 = resize @ cal["K1"], resize @ cal["K2"]
    r1, r2, p1, p2, *_ = cv2.stereoRectify(k1, cal["D1"], k2, cal["D2"], size, cal["R"], cal["T"],
                                             flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    maps = [cv2.initUndistortRectifyMap(k, cal[f"D{i}"], r, p, size, cv2.CV_16SC2)
            for i, k, r, p in [(1,k1,r1,p1),(2,k2,r2,p2)]]
    result = (size, p1, p2, maps)
    return (*result, r1) if with_left_rotation else result


def rectified(frame, size, maps):
    return cv2.remap(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), *maps, cv2.INTER_LINEAR)


def features(frame, mask, sift):
    points, descriptors = sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), mask)
    return np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 2), descriptors


def mutual(a, b):
    if a is None or b is None or min(len(a),len(b)) < 2:
        return np.empty((0,2), dtype=int)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def one(x,y):
        return {first.queryIdx:first.trainIdx for first,second in bf.knnMatch(x,y,k=2) if first.distance < .76*second.distance}

    forward, backward = one(a,b), one(b,a)
    return np.asarray([(i,j) for i,j in forward.items() if backward.get(j) == i], dtype=int).reshape(-1,2)


def triangulated(left, right, p1, p2):
    a,b = mutual(left[1],right[1]).T
    u,v = left[0][a],right[0][b]
    valid = (np.abs(u[:,1]-v[:,1]) < 2.) & ((u[:,0]-v[:,0]) * (-np.sign(p2[0,3])) > 3.)
    a,u,v = a[valid],u[valid],v[valid]
    if not len(a):
        return a, np.empty((0,3), dtype=np.float32)
    h = cv2.triangulatePoints(p1,p2,u.T,v.T).T
    xyz = h[:,:3] / h[:,3:]
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:,2]>=200.) & (xyz[:,2]<=950.)
    return a[valid], xyz[valid]


def dense_stereo(keys, luma, right, p1, p2, matcher):
    sign = -np.sign(p2[0,3])
    left_image, right_image = (luma,right) if sign > 0 else (cv2.flip(luma,1),cv2.flip(right,1))
    disparity = matcher.compute(left_image,right_image).astype(np.float32)/16.
    reverse = cv2.flip(matcher.compute(cv2.flip(right_image,1),cv2.flip(left_image,1)),1).astype(np.float32)/16.
    xy = np.clip(np.rint(keys).astype(int),[0,0],[luma.shape[1]-1,luma.shape[0]-1])
    sx = xy[:,0] if sign>0 else luma.shape[1]-1-xy[:,0]
    d = disparity[xy[:,1],sx]
    rx = np.clip(np.rint(sx-d).astype(int),0,luma.shape[1]-1)
    z = abs(p2[0,3]) / np.maximum(d, .001)
    supported = (d>3) & (np.abs(d-reverse[xy[:,1],rx])<2.) & (z>205.) & (z<880.)
    z = z[supported]
    u,v = keys[supported].T
    return np.flatnonzero(supported), np.c_[(u-p1[0,2])*z/p1[0,0],(v-p1[1,2])*z/p1[1,1],z].astype(np.float32)


def pnp(reference, points, pixels, k):
    if len(points) < 9:
        return None
    ok, rotation, translation, inliers = cv2.solvePnPRansac(
        points, pixels, k, None, iterationsCount=220, reprojectionError=2.7,
        confidence=.995, flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < max(8, int(len(points)*.32)):
        return None
    indices = inliers.ravel()
    points,pixels=points[indices],pixels[indices]
    rotation, translation = cv2.solvePnPRefineLM(points,pixels,k,None,rotation,translation)
    matrix=cv2.Rodrigues(rotation)[0]
    yaw=np.arctan2(matrix[0,2]-matrix[2,0],matrix[0,0]+matrix[2,2])

    def project(parameters):
        rvec=np.array([0.,parameters[0],0.])
        result,_=cv2.projectPoints(points,rvec,parameters[1:],k,None)
        return (result.reshape(-1,2)-pixels).ravel()

    fitted=least_squares(project,np.r_[yaw,translation.ravel()],loss="soft_l1",f_scale=1.8,max_nfev=35)
    support=(np.linalg.norm(fitted.fun.reshape(-1,2),axis=1)<4.).sum()
    if support < max(7,int(len(points)*.65)):
        return None
    rotation=np.array([0.,fitted.x[0],0.])
    translation=fitted.x[1:]
    w2c = np.eye(4)
    w2c[:3,:3], w2c[:3,3] = cv2.Rodrigues(rotation)[0], translation.ravel()
    c2w = np.linalg.inv(w2c)
    gap = np.linalg.inv(reference["pose"]) @ c2w
    angle = np.degrees(np.arccos(np.clip((np.trace(gap[:3,:3])-1)/2, -1., 1.)))
    if angle > 51 or np.linalg.norm(gap[:3,3]) > 275.:
        return None
    return c2w, len(indices)


def solve_pose(reference, frame, k, gray, mask):
    previous = reference["uv"].reshape(-1,1,2)
    tracked, flags, _ = cv2.calcOpticalFlowPyrLK(reference["gray"],gray,previous,None,winSize=(23,23),maxLevel=3)
    if tracked is not None:
        backward,status,_=cv2.calcOpticalFlowPyrLK(gray,reference["gray"],tracked,None,winSize=(23,23),maxLevel=3)
        if backward is not None:
            xy=tracked.reshape(-1,2)
            valid=flags.ravel().astype(bool)&status.ravel().astype(bool)
            valid&=np.linalg.norm((backward-previous).reshape(-1,2),axis=1)<.9
            ix,iy=np.clip(np.rint(xy).astype(int),[0,0],[mask.shape[1]-1,mask.shape[0]-1]).T
            valid&=mask[iy,ix]>0
            estimate=pnp(reference,reference["world"][valid],xy[valid],k)
            if estimate is not None:
                return estimate
    a,b = mutual(reference["des"], frame[1]).T
    return pnp(reference,reference["world"][a],frame[0][b],k)


def run(source, output, rectangle=None, back=False, *, method="auto", raft_root=None, raft_cache=False):
    source, output = Path(source).resolve(), Path(output)
    meta = read_json(source / "recording.json")
    if not meta.get("complete") or not (source / "calibration.npz").is_file():
        raise ValueError("완료된 좌우 녹화 폴더와 녹화 시 함께 저장한 보정 NPZ가 필요합니다.")
    if method not in ("auto", "reference", "stereo", "multiview", "raft", "raft_filtered", "raft_legacy"):
        raise ValueError("지원하는 웹캠 복원 방식을 선택하세요.")
    if method=="raft":
        from headfit_raft_registered import reconstruct_registered
        return reconstruct_registered(source,output,rectangle,back,raft_root=raft_root,raft_cache=raft_cache)
    output.mkdir(parents=True, exist_ok=True)
    use_saved = method=="reference" or (method=="auto" and uses_reference(reference_manifest(source),rectangle,back))
    if use_saved:
        if restore_reference(source, output, meta):
            return
        if method=="reference":
            raise ValueError("이 좌우 영상과 보정 파일은 기존 관측점을 만든 원본과 일치하지 않습니다. "
                             "원본 폴더를 확인하거나 ‘새 스테레오 복원’을 선택하세요.")
        print("등록된 원본과 영상 바이트가 달라 새 스테레오 복원을 실행합니다.", flush=True)
    raft = None
    use_consensus = method=="raft_filtered"
    if method in ("raft_legacy","raft_filtered"):
        from headfit_raft import RAFT_VOXEL_MM, RaftStereo, frame_voxels, fuse_surfaces
        raft = RaftStereo(raft_root)
        raft_clouds, raft_colors, raft_ids, raft_depths, raft_poses = [], [], [], [], []
    caps = [cv2.VideoCapture(str(source / f"{side}.avi")) for side in ("left", "right")]
    try:
        if not all(cap.isOpened() for cap in caps):
            raise ValueError("좌우 AVI를 열 수 없습니다.")
        raw_size = tuple(int(caps[0].get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        size,p1,p2,maps = rectification(source, raw_size)
        k = p1[:,:3].copy()
        total = int(meta["frames_per_video"])
        stride = max(1, int(meta.get("observed_saved_fps") or caps[0].get(cv2.CAP_PROP_FPS)) // 8)
        tracks=(FeatureTracks(k,stride),FeatureTracks(p2[:,:3],stride)) if method=="multiview" else None
        right_translation=np.linalg.solve(p2[:,:3],p2[:,3])-np.linalg.solve(k,p1[:,3])
        sift = cv2.SIFT_create(4200, contrastThreshold=.024)
        disparity_range=int(np.ceil((abs(p2[0,3])/200.)/16.))*16
        matcher=cv2.StereoSGBM_create(numDisparities=disparity_range,blockSize=5,P1=200,P2=800,
                                    uniquenessRatio=9,speckleWindowSize=48,speckleRange=2,
                                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        keyframes=deque(maxlen=8)
        poses,ids,clouds,colors=[],[],[],[]
        region,origin,anchor=None,None,None
        for i in range(total):
            if i % stride:
                if not all(cap.grab() for cap in caps):
                    raise ValueError(f"{i}번 좌우 프레임을 읽을 수 없습니다.")
                continue
            pair = [cap.read() for cap in caps]
            if not all(ok for ok,_ in pair):
                raise ValueError(f"{i}번 좌우 프레임을 읽을 수 없습니다.")
            frame_l,frame_r = [rectified(frame,size,mp) for (_,frame),mp in zip(pair,maps)]
            if region is None:
                region = auto_region(frame_l, rectangle)
            search = region.copy()
            if keyframes:
                old_xyz = keyframes[-1]["camera"]
                hp = old_xyz @ k.T
                span = np.percentile(hp[:,:2]/hp[:,2:], [8,92], axis=0) / size
                center = span.mean(axis=0)
                extent = np.maximum((region[2:]-region[:2])*.42, np.diff(span,axis=0)[0]*.67)
                search = np.clip(np.r_[center-extent,center+extent],0,1)
            right_search = search.copy()
            disparities = np.sort(-p2[0,3] / np.array([220.,850.])) / size[0]
            right_search[[0,2]] -= disparities[::-1]
            mask = head_mask(frame_l.shape,search,1.32)
            left = features(frame_l,mask,sift)
            right = features(frame_r,head_mask(frame_r.shape,np.clip(right_search,0,1),1.48),sift)
            gray=cv2.cvtColor(frame_l,cv2.COLOR_BGR2GRAY)
            matched,xyz = triangulated(left,right,p1,p2)
            if len(matched)<220:
                di,dp=dense_stereo(left[0],gray,cv2.cvtColor(frame_r,cv2.COLOR_BGR2GRAY),p1,p2,matcher)
                extra=~np.isin(di,matched)
                matched=np.r_[matched,di[extra]]
                xyz=np.vstack((xyz,dp[extra]))
            if len(xyz) < 10:
                continue
            z = float(np.median(keyframes[-1]["camera"][:,2] if keyframes else xyz[:,2]))
            valid = (xyz[:,2] > z-120.) & (xyz[:,2] < z+140.)
            matched,xyz = matched[valid],xyz[valid]
            if len(xyz) < 10:
                continue
            if not keyframes:
                pose = np.eye(4)
                origin = np.median(xyz, axis=0)
            else:
                indices=dict.fromkeys([len(keyframes)-1,max(0,len(keyframes)-3),max(0,len(keyframes)-7)])
                references=[keyframes[index] for index in indices]
                if not any(reference is anchor for reference in references):
                    references.append(anchor)
                estimate=next((result for reference in references
                               if (result:=solve_pose(reference,left,k,gray,mask)) is not None),None)
                if estimate is None:
                    continue
                pose = estimate[0]
            world = xyz @ pose[:3,:3].T + pose[:3,3]
            delta = world - origin
            keep = (np.abs(delta[:,0])<165.) & (np.abs(delta[:,1])<186.) & (delta[:,2]>-130.) & (delta[:,2]<165.)
            xyz,world,matched = xyz[keep],world[keep],matched[keep]
            if len(world)<9:
                continue
            xy = np.clip(np.rint(left[0][matched]).astype(int),[0,0],[size[0]-1,size[1]-1])
            if tracks is None:
                clouds.append(world)
                colors.append(frame_l[xy[:,1],xy[:,0],::-1])
                if raft is not None:
                    dense, color, depth = raft.surface(frame_l,frame_r,head_mask(frame_l.shape,search,1.05),p1,p2,xyz)
                    dense = dense @ pose[:3,:3].T + pose[:3,3]
                    offset = dense - origin
                    inside = ((abs(offset[:,0])<165.) & (abs(offset[:,1])<186.)
                              & (offset[:,2]>-130.) & (offset[:,2]<165.))
                    if inside.any():
                        dense, color = frame_voxels(dense[inside], color[inside])
                        raft_clouds.append(dense)
                        raft_colors.append(color)
                        raft_ids.append(i)
                        if raft_cache or use_consensus:
                            raft_depths.append(depth)
                            raft_poses.append(pose)
            else:
                tracks[0].add(i,gray,frame_l,head_mask(frame_l.shape,search,1.05),pose)
                right_pose=pose.copy()
                right_pose[:3,3]-=pose[:3,:3]@right_translation
                right_area=search.copy()
                right_area[[0,2]]+=p2[0,3]/(size[0]*np.median(xyz[:,2]))
                right_gray=cv2.cvtColor(frame_r,cv2.COLOR_BGR2GRAY)
                tracks[1].add(i,right_gray,frame_r,head_mask(frame_r.shape,np.clip(right_area,0,1),1.09),right_pose)
            keyframes.append({"des":left[1][matched],"world":world,"camera":xyz,"pose":pose,
                              "gray":gray,"uv":left[0][matched]})
            if anchor is None:
                anchor=keyframes[0]
            poses.append(pose)
            ids.append(i)
            if len(ids)%15 == 0:
                print(f"웹캠 프레임 {i+1}/{total} · 자세 {len(ids)}개",flush=True)
        if len(ids)<8 or ids[-1]-ids[0]<min(total//4,10):
            raise ValueError(f"머리 자세를 정합한 프레임이 {len(ids)}개입니다. 정면으로 시작한 촬영과 머리 영역을 확인하세요.")
        if tracks is None:
            results={"pipeline_id":"stereo_sequential_v1","webcam_method":"stereo",
                     "method":"Calibrated pair triangulation, checked SGBM disparity, SIFT/LK and level-rig temporal PnP"}
            points,rgb=reduced_cloud(np.vstack(clouds),np.vstack(colors),2.)
        else:
            points,rgb,stats=collect_tracks(tracks,origin)
            points,rgb=reduced_cloud(points,rgb,1.6)
            results={"pipeline_id":"multiview_tracks_v1","webcam_method":"multiview","feature_tracks":stats,
                     "method":"Temporal LK corner tracks triangulated from at least three registered image frames"}
        cad, transform = cad_frame(points,back=back)
        # Rare high disparities can be supported by a few accidental matches on the ceiling.
        # Keep the observed ring and omit this upper tail before deriving the helmet profile.
        upper_limit=float(np.percentile(cad[:,2],97)+12.)
        if raft is not None:
            detail = {**raft.metadata, "voxel_mm":RAFT_VOXEL_MM,
                      "dense_frame_ids":raft_ids, "roi_expansion":1.05, "pixel_sample_step":2}
            if use_consensus:
                from headfit_raft_fusion import fuse_consistent
                print("RAFT-Stereo · 여러 시점의 깊이 일치 검사 중",flush=True)
                dense,rgb,detail["fusion"] = fuse_consistent(
                    raft_clouds,raft_colors,raft_depths,np.stack(raft_poses),k,origin,
                )
                pipeline_id = "raft_stereo_consensus_v2"
                algorithm = "RAFT-Stereo with left-right and cross-view depth consistency"
            else:
                dense,rgb = fuse_surfaces(raft_clouds,raft_colors)
                detail["minimum_views_per_voxel"] = 2
                pipeline_id = "raft_stereo_dense_v1"
                algorithm = "RAFT-Stereo Middlebury disparity, left-right consistency and repeated-view fusion"
            cad = (dense - transform[:3,3]) @ transform[:3,:3]
            results = {
                "pipeline_id":pipeline_id, "webcam_method":method,
                "method":algorithm,
                "pose_method":"Shared SIFT/LK and calibrated stereo-seeded temporal PnP",
                "raft":detail,
            }
            if raft_cache:
                np.savez_compressed(output / "raft_views.npz", depth=np.stack(raft_depths),
                                    points=np.vstack(raft_clouds), rgb=np.vstack(raft_colors),
                                    offsets=np.r_[0,np.cumsum([len(x) for x in raft_clouds])],
                                    ids=raft_ids, poses=np.stack(raft_poses), K=k,
                                    origin=origin, cad_to_world=transform, upper_limit=upper_limit)
        accepted=cad[:,2]<=upper_limit
        finish_run(output,cad[accepted],rgb[accepted],transform,np.array(poses),ids,
                   {"mode":"webcam","source":str(source),"camera_size":list(raw_size),"size":list(size),
                    "K":k.tolist(),"pose_units":"mm","frame_count":total,"region":region.tolist(),
                    **results,"back":back,
                    "upper_outliers_removed":int((~accepted).sum()),
                    })
    finally:
        for cap in caps:
            cap.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--roi",nargs=4,type=float)
    parser.add_argument("--back",action="store_true")
    parser.add_argument("--method",choices=("auto","reference","stereo","multiview","raft","raft_filtered","raft_legacy"),default="auto")
    parser.add_argument("--raft-root",type=Path,help="RAFT-Stereo 설치 폴더")
    parser.add_argument("--raft-cache",action="store_true",help="재현 비교용 RAFT 깊이·시점별 점 저장")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    cv2.setRNGSeed(20455)
    run(args.source,args.output,args.roi,args.back,method=args.method,raft_root=args.raft_root,raft_cache=args.raft_cache)
