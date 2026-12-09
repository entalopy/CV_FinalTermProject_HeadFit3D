"""Reuse one published observed-point reconstruction for its exact source recording."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfile

from headfit_data import HERE, read_json, write_json

REFERENCE = HERE / "assets" / "webcam_reference"


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def reference_manifest(source):
    """Check the small calibration and file sizes before reviewing a recording."""
    path = REFERENCE / "manifest.json"
    if not path.is_file():
        return None
    spec = read_json(path)
    source = Path(source)
    files = spec["inputs"]
    if not all((source / name).is_file() and (source / name).stat().st_size == info["bytes"]
               for name, info in files.items()):
        return None
    if digest(source / "calibration.npz") != files["calibration.npz"]["sha256"]:
        return None
    return spec


def uses_reference(spec, rectangle, back):
    return bool(spec and back and (rectangle is None or list(rectangle) == spec["preview_region"]))


def restore_reference(source, output, recording):
    spec = reference_manifest(source)
    if spec is None or recording["frames_per_video"] != spec["frame_count"]:
        return False
    print("기존 특징점 기록과 좌우 원본·보정의 일치 여부 확인 중…", flush=True)
    if any(digest(source / name) != info["sha256"] for name, info in spec["inputs"].items()):
        return False
    for name, expected in spec["outputs"].items():
        asset = REFERENCE / name
        if digest(asset) != expected:
            raise ValueError("기존 관측점 또는 자세 파일의 해시가 달라졌습니다.")
        copyfile(asset, output / name)
    write_json(output / "reconstruction.json", {
        "mode": "webcam", "source": str(source), "pipeline_id": "observed_tracks_043542",
        "webcam_method": "reference",
        "method": "Verified original SIFT/LK multi-view observed tracks and stored poses",
        "reference_reused": True, "input_sha256": {k: v["sha256"] for k, v in spec["inputs"].items()},
        "cloud": "head_mm.ply", "trajectory": "trajectory.npz", "rectification": "virtual",
        **{key: spec[key] for key in ("camera_size", "size", "K", "pose_units",
                                     "frame_count", "points", "tracked_frames")},
    })
    print(f"기존 관측 특징점 그대로 불러옴 · RGB {spec['points']:,}점 · 원본·좌표 동일", flush=True)
    return True
