"""Record-indexed RealSense extraction and RGB-D reconstruction."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import cv2
import numpy as np
import open3d as o3d
import pyrealsense2 as rs

from headfit_data import auto_region, cad_frame, cv_read, cv_write, finish_run, head_mask, read_json, write_json


def preview(source, output):
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(str(Path(source).resolve()), repeat_playback=False)
    active = pipe.start(cfg)
    active.get_device().as_playback().set_real_time(False)
    try:
        for _ in range(15):
            color = pipe.wait_for_frames(3000).get_color_frame()
            if color:
                frame = np.asanyarray(color.get_data())
                if color.get_profile().format() == rs.format.rgb8:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv_write(output, frame)
                return
        raise ValueError("D455 녹화에서 컬러 프레임을 읽지 못했습니다.")
    finally:
        pipe.stop()


def extract(source, directory, interval_ms=133.):
    directory.mkdir(parents=True,exist_ok=True)
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device_from_file(str(Path(source).resolve()), repeat_playback=False)
    profile = pipe.start(cfg)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)
    align = rs.align(rs.stream.color)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    meta = {"width":intr.width,"height":intr.height,"fx":intr.fx,"fy":intr.fy,
            "cx":intr.ppx,"cy":intr.ppy,"depth_scale":depth_scale,"frames":[]}
    last_time, last_frame = -np.inf, -1
    try:
        while True:
            try:
                sample = pipe.wait_for_frames(3000)
            except RuntimeError:
                if playback.current_status() == rs.playback_status.stopped:
                    break
                raise
            color = sample.get_color_frame()
            if not color or color.get_frame_number()==last_frame or color.get_timestamp()<last_time+interval_ms-4.:
                continue
            sample = align.process(sample)
            depth,color = sample.get_depth_frame(),sample.get_color_frame()
            if not depth or not color:
                continue
            last_frame,last_time = color.get_frame_number(),color.get_timestamp()
            i = len(meta["frames"])
            bgr = np.asanyarray(color.get_data())
            if color.get_profile().format() == rs.format.rgb8:
                bgr = cv2.cvtColor(bgr,cv2.COLOR_RGB2BGR)
            cv_write(directory/f"color_{i:04d}.jpg",bgr)
            cv_write(directory/f"depth_{i:04d}.png",np.asanyarray(depth.get_data()))
            meta["frames"].append({"index":i,"timestamp_ms":last_time,"color_number":last_frame})
            if i % 35 == 0:
                print(f"D455 원본에서 정렬 깊이 추출 · {i+1}프레임",flush=True)
    finally:
        pipe.stop()
    if len(meta["frames"])<10:
        raise ValueError("정렬된 RGB-D 프레임이 10개 미만입니다. 완성된 녹화 파일을 선택하세요.")
    write_json(directory/"frames.json",meta)
    return meta


def poses_for(directory, meta, region):
    color = cv_read(directory/"color_0000.jpg")
    first_depth = cv_read(directory/"depth_0000.png",cv2.IMREAD_UNCHANGED)
    selected = auto_region(color,region)
    mask = head_mask(color.shape,selected,1.14)>0
    scale = meta["depth_scale"]
    z = first_depth.astype(float)*scale
    valid = mask & (z>.22)&(z<1.2)
    if valid.sum()<1000:
        raise ValueError("처음 지정한 영역에서 유효한 깊이가 부족합니다.")
    close = valid & (z < np.percentile(z[valid],45)+.08)
    v,u = np.nonzero(close)
    distance = float(np.median(z[close]))
    center = np.array([((np.median(u)-meta["cx"])/meta["fx"])*distance,
                       ((np.median(v)-meta["cy"])/meta["fy"])*distance,distance])
    intrinsic = o3d.camera.PinholeCameraIntrinsic(meta["width"],meta["height"],meta["fx"],meta["fy"],meta["cx"],meta["cy"])
    option = o3d.pipelines.odometry.OdometryOption()
    option.depth_diff_max, option.depth_min, option.depth_max = .065, .22, min(1.25,distance+.34)
    option.iteration_number_per_pyramid_level = o3d.utility.IntVector([20,10,5])
    jacobian = o3d.pipelines.odometry.RGBDOdometryJacobianFromHybridTerm()
    tracking_mask = head_mask(color.shape,selected,1.55)>0

    def rgbd(i):
        rgb=cv2.cvtColor(cv_read(directory/f"color_{i:04d}.jpg"),cv2.COLOR_BGR2RGB)
        depth=cv_read(directory/f"depth_{i:04d}.png",cv2.IMREAD_UNCHANGED)
        depth[~tracking_mask]=0
        return o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb),o3d.geometry.Image(depth),1/scale,option.depth_max,True)

    previous = rgbd(0)
    ids,poses = [0],[np.eye(4)]
    previous_motion = np.eye(4)
    for i in range(1,len(meta["frames"])):
        current = rgbd(i)
        initial = previous_motion if i == ids[-1]+1 else np.eye(4)
        ok,move,_ = o3d.pipelines.odometry.compute_rgbd_odometry(previous,current,intrinsic,initial,jacobian,option)
        angle = np.degrees(np.arccos(np.clip((np.trace(move[:3,:3])-1)/2,-1,1)))
        if not ok or angle>21 or np.linalg.norm(move[:3,3])>.13:
            continue
        ids.append(i)
        poses.append(poses[-1] @ np.linalg.inv(move))
        previous, previous_motion = current,move
        if len(ids)%25 == 0:
            print(f"D455 자세 정합 {i+1}/{len(meta['frames'])} · {len(ids)}개",flush=True)
    if len(ids)<10 or ids[-1]-ids[0]<min(12,len(meta["frames"])//3):
        raise ValueError(f"D455 자세 정합에 성공한 프레임이 {len(ids)}개입니다. 흔들림과 머리 영역을 확인하세요.")
    return ids,np.asarray(poses),center,intrinsic,selected


def integrate(directory, meta, ids, poses, center, intrinsic):
    grid=o3d.t.geometry.VoxelBlockGrid(attr_names=("tsdf","weight","color"),
        attr_dtypes=(o3d.core.float32,)*3,attr_channels=(1,1,3),voxel_size=.002,
        block_resolution=16,block_count=3500)
    k=o3d.core.Tensor(intrinsic.intrinsic_matrix,o3d.core.float64)
    vv,uu=np.mgrid[:meta["height"],:meta["width"]]
    rx,ry=(uu-meta["cx"])/meta["fx"],(vv-meta["cy"])/meta["fy"]
    footprint=np.ones((3,3),np.uint8)
    for index, (i,pose) in enumerate(zip(ids,poses)):
        raw=cv_read(directory/f"depth_{i:04d}.png",cv2.IMREAD_UNCHANGED)
        z=raw.astype(np.float32)*meta["depth_scale"]
        points=np.stack((rx*z,ry*z,z),axis=-1)@pose[:3,:3].T+pose[:3,3]
        relative=points-center
        mask=(z>.22)&(z<1.2)&np.all(relative>[-.157,-.196,-.105],axis=-1)&np.all(relative<[.157,.126,.19],axis=-1)
        near=cv2.erode(np.where(z>0,z,10),footprint)
        mask&=(cv2.dilate(z,footprint)-near)<.031
        if mask.sum()<500:
            continue
        filtered=cv2.bilateralFilter(z,5,.008,2)
        filtered[~mask]=0
        color=cv2.cvtColor(cv_read(directory/f"color_{i:04d}.jpg"),cv2.COLOR_BGR2RGB)
        depth=o3d.t.geometry.Image(np.uint16(np.clip(filtered*1000,0,65535)))
        rgb=o3d.t.geometry.Image(color)
        transform=o3d.core.Tensor(np.linalg.inv(pose),o3d.core.float64)
        blocks=grid.compute_unique_block_coordinates(depth,k,transform,1000.,1.2,6.)
        grid.integrate(blocks,depth,rgb,k,transform,1000.,1.2,6.)
        if index%25==0:
            print(f"D455 TSDF 통합 {index+1}/{len(ids)}",flush=True)
    shell=grid.extract_triangle_mesh(weight_threshold=2.5).to_legacy()
    if len(shell.vertices)<150:
        raise ValueError("얼굴과 후두부의 깊이 지지가 부족하여 표면을 복원하지 못했습니다.")
    labels,sizes,_=shell.cluster_connected_triangles()
    shell.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)]<max(60,int(max(sizes)*.025)))
    shell.remove_unreferenced_vertices()
    return shell


def run(source, output, roi=None, back=False):
    source,output=Path(source),Path(output)
    directory=output/"rgbd"
    meta=extract(source,directory)
    ids,poses,center,intrinsic,region=poses_for(directory,meta,roi)
    mesh=integrate(directory,meta,ids,poses,center,intrinsic)
    cloud=o3d.geometry.PointCloud(mesh.vertices)
    cloud.colors=mesh.vertex_colors
    cloud=cloud.voxel_down_sample(.003)
    cad,world=cad_frame(np.asarray(cloud.points)*1000.,back=back)
    transform=world.copy()
    transform[:3,:]/=1000.
    rgb=np.round(np.asarray(cloud.colors)*255).astype(np.uint8)
    if len(rgb)!=len(cad):
        rgb=np.full((len(cad),3),180,np.uint8)
    times=[frame["timestamp_ms"] for frame in meta["frames"]]
    k=intrinsic.intrinsic_matrix
    finish_run(output,cad,rgb,transform,poses,ids,{"mode":"depth","source":str(source),
        "rgbd_directory":str(directory),"size":[meta["width"],meta["height"]],
        "K":k.tolist(),"pose_units":"m","depth_scale":meta["depth_scale"],"frame_count":len(times),
        "timestamps_ms":times,"region":region.tolist(),"method":"RGB-D odometry and TSDF"})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--roi",nargs=4,type=float)
    parser.add_argument("--back",action="store_true")
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    cv2.setNumThreads(4)
    if args.preview:
        preview(args.source,args.output)
    else:
        run(args.source,args.output,args.roi,args.back)
