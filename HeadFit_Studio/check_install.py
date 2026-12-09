"""Check imports, bundled samples and optional CUDA support."""

import argparse
import importlib
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raft", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for module in (
        "tkinter", "numpy", "scipy", "cv2", "PIL", "trimesh", "open3d",
        "pyrealsense2", "cadquery", "shapely", "numba", "imageio_ffmpeg", "pycolmap",
    ):
        importlib.import_module(module)
        print(f"OK  {module}", flush=True)
    for path in (
        "samples/d455/capture.db3", "samples/webcam/left.avi", "samples/webcam/right.avi",
        "samples/webcam/calibration.npz", "samples/webcam/recording.json",
        "raft_runtime/raftstereo-middlebury.pth",
    ):
        if not (root / path).is_file():
            raise SystemExit(f"Missing file: {path}")
    if args.raft:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("PyTorch cannot access an NVIDIA CUDA GPU.")
        print(f"OK  CUDA: {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
