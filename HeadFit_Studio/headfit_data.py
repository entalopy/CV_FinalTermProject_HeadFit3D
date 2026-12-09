"""Files and common transforms for independent HeadFit sessions."""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    for key in ("data_root", "cad_project", "depth_recorder", "ar_renderer",
                "raft_root", "torch_packages", "cad_python", "depth_python"):
        if config.get(key):
            config[key] = str((path.parent / config[key]).resolve())
    for key in ("cad_python", "depth_python"):
        config.setdefault(key, sys.executable)
    for example in config.get("examples", {}).values():
        example["path"] = str((path.parent / example["path"]).resolve())
    return config


def write_json(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def new_directory(parent, prefix):
    folder = Path(parent) / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def cv_write(path, image, quality=94):
    suffix = Path(path).suffix.lower()
    options = [cv2.IMWRITE_JPEG_QUALITY, quality] if suffix in (".jpg", ".jpeg") else []
    ok, encoded = cv2.imencode(suffix, image, options)
    if not ok:
        raise RuntimeError(f"프레임을 저장하지 못했습니다. {path}")
    Path(path).write_bytes(encoded.tobytes())


def cv_read(path, mode=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.fromfile(path, np.uint8), mode)
    if image is None:
        raise ValueError(f"프레임을 읽지 못했습니다. {path}")
    return image


def auto_region(frame, rectangle=None):
    """Return a head search rectangle as normalized left/top/right/bottom."""
    if rectangle is not None:
        return np.asarray(rectangle, float)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    shrink = min(1., 520 / w)
    small = cv2.resize(gray, None, fx=shrink, fy=shrink)
    name = "haarcascade_frontalface_default.xml"
    asset = HERE / "assets" / name
    bundled = Path(cv2.data.haarcascades) / name
    cascade_path = asset if asset.is_file() else bundled
    if not cascade_path.is_file():
        return np.array([.28, .12, .72, .73])
    cascade = cv2.CascadeClassifier()
    # OpenCV's Windows filename loader can reject Unicode installation paths.
    data = cv2.FileStorage(cascade_path.read_text(encoding="utf-8"),cv2.FILE_STORAGE_READ|cv2.FILE_STORAGE_MEMORY)
    try:
        loaded = data.isOpened() and cascade.read(data.getFirstTopLevelNode())
    finally:
        data.release()
    if not loaded or cascade.empty():
        return np.array([.28, .12, .72, .73])
    faces = cascade.detectMultiScale(small, 1.1, 5, minSize=(24, 24))
    faces = [face / shrink for face in faces if abs((face[0]+face[2]/2)/shrink-w/2) < .19*w]
    if faces:
        x, y, fw, fh = max(faces, key=lambda box: box[2] * box[3])
        return np.clip([(x-.38*fw)/w, (y-.56*fh)/h, (x+1.38*fw)/w, (y+1.28*fh)/h], 0, 1)
    return np.array([.28, .12, .72, .73])


def head_mask(shape, region, expansion=1.):
    h, w = shape[:2]
    x0, y0, x1, y1 = np.asarray(region) * [w, h, w, h]
    center = (int((x0+x1)/2), int((y0+y1)/2))
    axes = (max(1, int((x1-x0)*expansion/2)), max(1, int((y1-y0)*expansion/2)))
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    return mask


def cad_frame(points_mm, *, back=False):
    basis = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    if back:
        basis[:2] *= -1.
    coordinates = np.asarray(points_mm) @ basis.T
    low, high = np.percentile(coordinates, (5, 95), axis=0)
    center = (low + high) / 2
    center[2] = np.percentile(coordinates[:, 2], 97) - 117.
    transform = np.eye(4)
    transform[:3, :3] = basis.T
    transform[:3, 3] = basis.T @ center
    return coordinates - center, transform


def write_cloud(path, xyz, rgb):
    xyz = np.asarray(xyz, np.float32)
    rgb = np.asarray(rgb, np.uint8)
    if len(xyz) < 60 or xyz.shape != rgb.shape or not np.isfinite(xyz).all():
        raise ValueError("복원된 두상 관측점이 부족합니다. 촬영 범위와 머리 위치를 확인하세요.")
    records = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    records["xyz"], records["rgb"] = xyz, rgb
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with Path(path).open("wb") as stream:
        stream.write(header.encode("ascii"))
        records.tofile(stream)


def reduced_cloud(points, colors, resolution):
    indices = np.unique(np.floor(points/resolution).astype(np.int64), axis=0, return_index=True)[1]
    xyz, rgb = points[indices], colors[indices]
    if len(xyz) >= 100:
        support = cKDTree(xyz).query_ball_point(xyz, max(12., resolution*4), return_length=True)
        if (support >= 3).sum() >= 100:
            xyz, rgb = xyz[support >= 3], rgb[support >= 3]
    return xyz, rgb


def finish_run(folder, cloud_mm, rgb, transform, poses, ids, metadata, *, left_optical_poses=None):
    folder = Path(folder)
    loc = folder / "head_mm.ply"
    write_cloud(loc, cloud_mm, rgb)
    trajectory = {"ids":np.asarray(ids,int),"poses":poses,"cad_to_world":transform}
    if left_optical_poses is not None:
        trajectory["left_optical_poses"] = left_optical_poses
    np.savez_compressed(folder / "trajectory.npz", **trajectory)
    write_json(folder / "reconstruction.json", {**metadata, "cloud": loc.name, "trajectory": "trajectory.npz",
                                                "points": len(cloud_mm), "tracked_frames": len(ids)})
    print(f"복원 완료 · 관측점 {len(cloud_mm):,}개 · 자세 {len(ids)}프레임", flush=True)
