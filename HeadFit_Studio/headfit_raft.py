"""RAFT-Stereo disparity and multi-frame voxel fusion for rectified webcams."""

from argparse import Namespace
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from headfit_data import reduced_cloud


class RaftStereo:
    def __init__(self, runtime):
        root = Path(runtime or Path(__file__).resolve().parent.parent / "headfit_raft")
        repo = root / "RAFT-Stereo"
        weights = root / "raftstereo-middlebury.pth"
        if not (repo / "core" / "raft_stereo.py").is_file() or not weights.is_file():
            raise ValueError(f"RAFT-Stereo 모델 파일을 찾을 수 없습니다. 설치 폴더: {root}")
        sys.path.append(str(root / "packages"))
        if os.environ.get("HEADFIT_TORCH_PACKAGES"):
            sys.path.append(os.environ["HEADFIT_TORCH_PACKAGES"])
        try:
            import torch
        except ImportError as error:
            raise ValueError(f"RAFT-Stereo용 PyTorch를 불러오지 못했습니다. 설치 폴더: {root}") from error
        if not torch.cuda.is_available():
            raise ValueError("RAFT-Stereo 실험에는 CUDA를 사용할 수 있는 NVIDIA GPU가 필요합니다.")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        sys.path.insert(0, str(repo))
        from core.raft_stereo import RAFTStereo
        from core.utils.utils import InputPadder

        self.torch = torch
        self.padder = InputPadder
        self.iterations = 24
        self.max_width = 768
        config = Namespace(hidden_dims=[128] * 3, corr_implementation="reg",
                           shared_backbone=False, corr_levels=4, corr_radius=4, n_downsample=2,
                           n_gru_layers=3, slow_fast_gru=False, context_norm="batch",
                           mixed_precision=True)
        model = RAFTStereo(config)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
        self.model = model.eval().to("cuda")
        self.metadata = {
            "checkpoint": weights.name, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(), "iterations": self.iterations,
            "max_input_width": self.max_width, "left_right_tolerance_px": 1.75,
        }
        print(f"RAFT-Stereo · Middlebury · {self.metadata['gpu']}", flush=True)

    def disparities(self, left, right, sign):
        h, w = left.shape[:2]
        width = min(w, self.max_width)
        size = width, round(h * width / w)
        frames = [cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in (left, right)]
        if sign < 0:
            frames = [cv2.flip(frame, 1) for frame in frames]
        a, b = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]
        torch = self.torch
        with torch.inference_mode():
            first = torch.from_numpy(np.stack((a, b[:, ::-1]))).permute(0, 3, 1, 2).to("cuda", dtype=torch.float32)
            second = torch.from_numpy(np.stack((b, a[:, ::-1]))).permute(0, 3, 1, 2).to("cuda", dtype=torch.float32)
            padder = self.padder(first.shape, divis_by=32)
            first, second = padder.pad(first, second)
            _, flow = self.model(first, second, iters=self.iterations, test_mode=True)
            forward, reverse = -padder.unpad(flow)[:, 0].float().cpu().numpy()
        scale = w / width
        return tuple(
            cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR) * scale
            for frame in (forward, reverse[:, ::-1])
        )

    def surface(self, left, right, mask, p1, p2, seeds):
        sign = -np.sign(p2[0, 3])
        disparity, reverse = self.disparities(left, right, sign)
        h, w = disparity.shape
        rows, cols = np.indices((h, w), dtype=np.float32)
        x_right = cols - disparity
        other = cv2.remap(reverse, x_right, rows, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        # stereoRectify(CALIB_ZERO_DISPARITY) puts both principal points at the same x.
        depth = abs(p2[0, 3]) / np.maximum(disparity, .001)
        low, high = np.percentile(seeds[:, 2], (10, 90))
        inside = mask > 0 if sign > 0 else mask[:, ::-1] > 0
        finite = np.isfinite(disparity)
        smooth_depth = np.where(finite, depth, 0).astype(np.float32)
        kernel = np.ones((3, 3), np.uint8)
        jump = cv2.dilate(smooth_depth, kernel) - cv2.erode(smooth_depth, kernel)
        supported = (inside & finite & (x_right >= 0) & (x_right < w - 1)
                     & (disparity > 3.) & (abs(disparity-other) < self.metadata["left_right_tolerance_px"])
                     & (depth > max(205., low-24.)) & (depth < min(880., high+24.))
                     & (jump < 18.))
        sampled = np.zeros_like(supported)
        sampled[::2, ::2] = True
        row, col = np.nonzero(supported & sampled)
        z = depth[row, col]
        u = col if sign > 0 else w-1-col
        xyz = np.c_[(u-p1[0, 2])*z/p1[0, 0], (row-p1[1, 2])*z/p1[1, 1], z]
        metric_depth = np.where(supported, depth, 0).astype(np.float32)
        if sign < 0:
            metric_depth = np.ascontiguousarray(metric_depth[:, ::-1])
        return xyz, left[row, u, ::-1], metric_depth


RAFT_VOXEL_MM = 3.


def frame_voxels(points, rgb):
    """Take at most one sample from each voxel in a given camera view."""
    cells = np.floor(points / RAFT_VOXEL_MM).astype(np.int32)
    _, first = np.unique(cells, axis=0, return_index=True)
    return points[first], rgb[first]


def fuse_surfaces(clouds, colors):
    """Fuse repeated surface observations and drop isolated samples."""
    if not clouds:
        raise ValueError("RAFT-Stereo에서 좌우 일치 검사를 통과한 표면점이 없습니다.")
    xyz, rgb = np.vstack(clouds), np.vstack(colors)
    cells = np.floor(xyz / RAFT_VOXEL_MM).astype(np.int32)
    _, first, votes = np.unique(cells, axis=0, return_index=True, return_counts=True)
    repeated = votes >= 2
    if repeated.sum() < 60:
        raise ValueError("두 프레임 이상에서 관측한 RAFT-Stereo 표면점이 부족합니다.")
    selected = first[repeated]
    return reduced_cloud(xyz[selected], rgb[selected], RAFT_VOXEL_MM)
