"""Estimate both webcams' effective poses from the static scene around the head."""

import argparse
import itertools
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from headfit_data import read_json


def virtual_cameras(source, raw_size):
    with np.load(source/"calibration.npz", allow_pickle=False) as saved:
        cal = {key:saved[key] for key in saved.files}
    if tuple(cal["image_size"]) != tuple(raw_size):
        raise ValueError("웹캠 영상과 보정 파일 해상도가 다릅니다.")
    baseline = float(np.linalg.norm(cal["T"]))
    if not 35 <= baseline <= 250:
        raise ValueError("카메라 기선 단위를 mm로 저장한 보정이 필요합니다.")
    scale = min(1.,960/raw_size[0])
    size = tuple(round(x*scale) for x in raw_size)
    k = np.diag([scale,scale,1.]) @ ((cal["K1"]+cal["K2"])*.5)
    k[:2,2] = np.array(size)*.5-.5
    maps = [cv2.initUndistortRectifyMap(cal["K"+side],cal["D"+side],None,k,size,cv2.CV_16SC2)
            for side in ("1","2")]
    return size,k,maps,baseline,cal


def video_pairs(source, names, indices):
    caps = [cv2.VideoCapture(str(source/names[side])) for side in ("left","right")]
    try:
        if not all(cap.isOpened() for cap in caps):
            raise ValueError("좌우 AVI를 열 수 없습니다.")
        targets = set(indices)
        for i in range(max(targets)+1):
            if i not in targets:
                if not all(cap.grab() for cap in caps):
                    raise ValueError(f"{i}번 AVI 프레임을 읽을 수 없습니다.")
                continue
            pair = [cap.read() for cap in caps]
            if not all(ok for ok,_ in pair):
                raise ValueError(f"{i}번 AVI 프레임을 읽을 수 없습니다.")
            yield i,[image for _,image in pair]
    finally:
        for cap in caps:
            cap.release()


def first_virtual_left(source, recording, maps=None):
    if maps is None:
        _, _, maps, _, _ = virtual_cameras(source, recording["image_size"])
    _, (left, _) = next(video_pairs(source, recording["files"], [0]))
    return cv2.remap(left, *maps[0], cv2.INTER_LINEAR)


def scene_mask(image, roi):
    height,width = image.shape[:2]
    left,top,right,bottom = roi
    mask = np.ones((height,width),np.uint8)*255
    x0,x1 = np.clip([left-.05,right+.13],0,1)*width
    # Keep scene features around the whole subject's motion envelope.
    mask[round(max(0,top-.04)*height):round(min(1,bottom+.12)*height),round(x0):round(x1)] = 0
    mask[:12] = mask[-12:] = 0
    mask[:,:12] = mask[:,-12:] = 0
    return mask


def fit_stereo_alignment(db, ids, k, cal):
    """Fit a shared small rotation/baseline direction correction on image matches."""
    pairs = []
    for i in ids:
        left,right = [db.read_image_with_name(f"{side}{i:06d}.jpg").image_id for side in "LR"]
        if not db.exists_two_view_geometry(left,right):
            continue
        good = db.read_two_view_geometry(left,right).inlier_matches
        if len(good)<25:
            continue
        good = good[np.linspace(0,len(good)-1,min(130,len(good)),dtype=int)]
        xyz = [np.c_[db.read_keypoints(image_id)[indices,:2]-.5,np.ones(len(indices))]
               for image_id,indices in zip((left,right),good.T)]
        pairs.append((i,np.stack(xyz)))
    base_r,base_t = cal["R"],cal["T"].ravel()
    summary = {"accepted":False,"matched_frame_pairs":len(pairs)}
    if len(pairs)<12:
        return base_r,base_t,summary
    nominal_length = np.linalg.norm(base_t)
    direction = base_t/nominal_length
    inverse = np.linalg.inv(k)
    train = np.concatenate([p for j,(_,p) in enumerate(pairs) if j%5],axis=1)
    test = np.concatenate([p for j,(_,p) in enumerate(pairs) if j%5==0],axis=1)

    def extrinsics(parameters):
        r = Rotation.from_rotvec(parameters[:3]).as_matrix()@base_r
        t = direction+np.r_[0.,parameters[3:]]
        return r, t*(nominal_length/np.linalg.norm(t))

    def errors(parameters,points):
        r,t = extrinsics(parameters)
        skew = np.cross(t,np.eye(3),axis=-1).T
        f = inverse.T@skew@r@inverse
        a,b = points
        left = b@f
        right = a@f.T
        scale = np.sqrt((left[:,:2]**2+right[:,:2]**2).sum(axis=1)*.5)
        return np.sum(b*right,axis=1)/scale

    start = np.zeros(5)
    bound = np.array([.035,.035,.035,.09,.09])
    fit = least_squares(errors,start,args=(train,),bounds=(-bound,bound),loss="soft_l1",f_scale=1.5)
    before,after = (np.percentile(abs(errors(x,test)),[50,95]) for x in (start,fit.x))
    accepted = bool(np.all(after<before*.90))
    summary.update(accepted=accepted,holdout_pairs=[i for j,(i,_) in enumerate(pairs) if j%5==0],
                   holdout_points=test.shape[1],epipolar_px_before=before.tolist(),epipolar_px_after=after.tolist(),
                   rotation_change_deg=float(np.rad2deg(np.linalg.norm(fit.x[:3]))),
                   baseline_direction_delta_mm=float(np.linalg.norm(extrinsics(fit.x)[1]-base_t)))
    print(f"스테레오 정류 검증 · P95 {before[1]:.2f} → {after[1]:.2f} px · 적용 {accepted}",flush=True)
    r,t = extrinsics(fit.x if accepted else start)
    return r,t,summary


def pose_model(source, directory, meta, roi, *, step=2, prepared=None):
    packages = Path(__file__).resolve().parent/"pose_packages"
    if packages.is_dir():
        sys.path.append(str(packages))
    try:
        import pycolmap as colmap
    except ImportError as error:
        raise ValueError("RAFT 시점 보정에는 pycolmap==4.2.1 설치가 필요합니다.") from error
    colmap.set_random_seed(87)
    raw_size = tuple(meta["image_size"])
    size,k,maps,baseline,cal = virtual_cameras(source,raw_size)
    total = int(meta["frames_per_video"])
    ids = sorted(set(range(0,total,step)) | {total-1})
    images_dir = directory/"images"
    masks_dir = directory/"masks"
    directory.mkdir(parents=True,exist_ok=True)
    images_dir.mkdir(parents=True)
    masks_dir.mkdir()
    for i,pair in (() if prepared else video_pairs(source,meta["files"],ids)):
        for side,image,mp in zip("LR",pair,maps):
            if image.shape[1::-1] != raw_size:
                raise ValueError("좌우 영상 해상도가 녹화 메타데이터와 다릅니다.")
            image = cv2.remap(image,*mp,cv2.INTER_LINEAR)
            name = f"{side}{i:06d}.jpg"
            cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,96])[1].tofile(images_dir/name)
            cv2.imencode(".png",scene_mask(image,roi))[1].tofile(masks_dir/(name+".png"))
    pairs = set()

    def add(s1,i,s2,j):
        a,b = f"{s1}{i:06d}.jpg",f"{s2}{j:06d}.jpg"
        if a!=b:
            pairs.add(tuple(sorted((a,b))))

    for n,i in enumerate(ids):
        for side in "LR":
            for offset in (1,2,4):
                if n+offset<len(ids):
                    add(side,i,side,ids[n+offset])
        for j in ids[max(0,n-2):n+3]:
            add("L",i,"R",j)
    if len(ids)>=24:
        for i,j in itertools.product(ids[:9:2],ids[-13::2]):
            for side in "LR":
                add(side,i,side,j)
    pair_file = directory/"pairs.txt"
    pair_file.write_text("".join(f"{a} {b}\n" for a,b in sorted(pairs)),encoding="ascii")
    db = directory/"scene.db"
    reader = colmap.ImageReaderOptions(camera_model="PINHOLE",mask_path=masks_dir,
               camera_params=",".join(map(str,[k[0,0],k[1,1],k[0,2]+.5,k[1,2]+.5])))
    extraction = colmap.FeatureExtractionOptions(num_threads=6,max_image_size=960)
    extraction.sift.max_num_features = 3800
    print(f"스테레오 장면 특징점 · {len(ids)*2} 영상 / {len(pairs)} 짝",flush=True)
    if prepared:
        shutil.copyfile(prepared/"scene.db",db)
    else:
        colmap.extract_features(db,images_dir,camera_mode=colmap.CameraMode.SINGLE,
                                reader_options=reader,extraction_options=extraction,device=colmap.Device.cpu)
    matching = colmap.FeatureMatchingOptions(num_threads=6,max_num_matches=3800)
    verification = colmap.TwoViewGeometryOptions()
    verification.ransac.max_error = 3
    verification.ransac.random_seed = 87
    if not prepared:
        colmap.match_image_pairs(db,matching_options=matching,verification_options=verification,
                           pairing_options=colmap.ImportedPairingOptions(match_list_path=pair_file),device=colmap.Device.cpu)
    with colmap.Database.open(db) as scene_db:
        stereo_r,stereo_t,alignment = fit_stereo_alignment(scene_db,ids,k,cal)
        scene_db.clear_frames()
        scene_db.clear_rigs()
        camera = colmap.Camera(scene_db.read_camera(1).todict())
        camera.camera_id = 2
        scene_db.write_camera(camera,use_camera_id=True)
        for image in scene_db.read_all_images():
            if image.name.startswith("R"):
                image.camera_id = 2
                scene_db.update_image(image)
        rig = colmap.RigConfig(cameras=[
            colmap.RigConfigCamera(ref_sensor=True,image_prefix="L"),
            colmap.RigConfigCamera(image_prefix="R",cam_from_rig=colmap.Rigid3d(
                colmap.Rotation3d(stereo_r),stereo_t))])
        colmap.apply_rig_config([rig],scene_db)
    sparse_dir = directory/"sparse"
    sparse_dir.mkdir()
    options = colmap.IncrementalPipelineOptions(num_threads=1,random_seed=87,ba_refine_focal_length=False,
                ba_refine_extra_params=False,ba_refine_principal_point=False,extract_colors=False,
                min_model_size=10,max_num_models=2,ba_global_frames_ratio=1.35,
                ba_refine_sensor_from_rig=False,structure_less_registration_fallback=False)
    options.mapper.init_min_num_inliers = 45
    options.mapper.init_min_tri_angle = 4
    options.mapper.abs_pose_max_error = 4.5
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    options.mapper.abs_pose_min_num_inliers = 17
    options.mapper.abs_pose_min_inlier_ratio = .16
    options.mapper.filter_max_reproj_error = 3.5
    models = colmap.incremental_mapping(db,prepared/"images" if prepared else images_dir,sparse_dir,options=options)
    if not models:
        raise ValueError("고정된 배경에서 스테레오 궤적을 추정할 수 없습니다.")
    scene = max(models.values(),key=lambda model:model.num_reg_images())
    left,right = {},{}
    views = {}
    for view in scene.images.values():
        if not view.has_pose:
            continue
        i = int(Path(view.name).stem[1:])
        pose = view.cam_from_world().inverse()
        transform = np.eye(4)
        transform[:3,:3],transform[:3,3] = pose.rotation.matrix(),pose.translation
        (left if view.name.startswith("L") else right)[i] = transform
        views[view.name] = view
    paired = sorted(left.keys()&right.keys())
    measured_baselines = np.asarray([np.linalg.norm(left[i][:3,3]-right[i][:3,3]) for i in paired])
    if len(paired)<max(8,len(ids)//2):
        raise ValueError(f"좌우에 공통으로 정합된 장면이 {len(paired)}프레임입니다.")
    # One scale for the entire trajectory. Per-frame baseline changes remain
    # visible and are not rounded off before computing each pair's geometry.
    scale = baseline / np.median(measured_baselines)
    anchor = np.linalg.inv(left[paired[0]])
    for poses in (left,right):
        for i,pose in poses.items():
            normalized = anchor@pose
            normalized[:3,3] *= scale
            poses[i] = normalized
    stats = []
    for name,view in sorted(views.items()):
        points = [(np.array(obs.xy),np.array(scene.point3D(obs.point3D_id).xyz))
                  for obs in view.points2D if obs.has_point3D()]
        if points:
            pixels,xyz = (np.stack(items) for items in zip(*points))
            ext = view.cam_from_world()
            cam = xyz @ ext.rotation.matrix().T + ext.translation
            proj = cam @ k.T
            errors = np.linalg.norm(proj[:,:2]/proj[:,2:]-(pixels-.5),axis=1)
            stats.append({"frame":name,"inlier_observations":len(points),
                          "reprojection_px_p50_p95":np.percentile(errors,[50,95]).tolist()})
    data = {"paired_keyframes":paired,"requested_keyframes":ids,
            "effective_baseline_mm_p05_p50_p95":np.percentile(measured_baselines*scale,[5,50,95]).tolist(),
            "metric_scale":float(scale),"reference_baseline_mm":baseline,"registered_images":len(views),
            "registered_landmarks":scene.num_points3D(),"alignment":alignment,
            "bundle_reprojection_px":scene.compute_mean_reprojection_error(),
            "per_image_bundle_reprojection":stats}
    print(f"장면 정합 · {len(views)}/{len(ids)*2} 영상 · {len(paired)} 좌우 자세 짝",flush=True)
    return left,right,data


def interpolate_poses(poses, total, max_gap=6):
    """Interpolate only between nearby, actually registered keyframes."""
    ids = np.array(sorted(poses))
    known = np.stack([poses[i] for i in ids])
    if len(ids)<2:
        return poses
    slerp = Slerp(ids,Rotation.from_matrix(known[:,:3,:3]))
    result = dict(poses)
    for i in range(total):
        upper = np.searchsorted(ids,i)
        if i in poses or upper==0 or upper==len(ids) or ids[upper]-ids[upper-1]>max_gap:
            continue
        fraction = (i-ids[upper-1])/(ids[upper]-ids[upper-1])
        current = np.eye(4)
        current[:3,:3] = slerp(i).as_matrix()
        current[:3,3] = (1-fraction)*known[upper-1,:3,3]+fraction*known[upper,:3,3]
        result[i] = current
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("--step",type=int,default=2)
    parser.add_argument("--prepared",type=Path)
    args = parser.parse_args()
    import json
    cv2.setNumThreads(4)
    left,right,stats = pose_model(args.source,args.destination,read_json(args.source/"recording.json"),
                                 [.32,.045,.67,.65],step=args.step,prepared=args.prepared)
    (args.destination/"scene.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    np.savez(args.destination/"scene_poses.npz",left_ids=sorted(left),right_ids=sorted(right),
              left=np.stack([left[i] for i in sorted(left)]),right=np.stack([right[i] for i in sorted(right)]))
