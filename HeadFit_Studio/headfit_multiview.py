"""Recover RGB landmarks from repeated 2D observations in the current recording."""

from itertools import chain
from math import ceil

import cv2
import numpy as np


MIN_OBSERVATIONS = 3
MIN_PARALLAX_DEG = 2.5
TRACK_LENGTH = 24
REPROJECTION_LIMIT_PX = 2.5


def triangulate(pixels, projections):
    horizontal = pixels[:, 0, None] * projections[:, 2] - projections[:, 0]
    vertical = pixels[:, 1, None] * projections[:, 2] - projections[:, 1]
    _, _, vectors = np.linalg.svd(np.vstack((horizontal, vertical)), full_matrices=False)
    point = vectors[-1]
    return point[:3] / point[3] if abs(point[3]) > 1.e-9 else None


def reprojection(point, pixels, projections):
    homogeneous = projections[:, :, :3] @ point + projections[:, :, 3]
    depths = homogeneous[:, 2]
    error = np.linalg.norm(homogeneous[:, :2] / np.maximum(depths[:, None], 1.e-8) - pixels, axis=1)
    valid = (error <= REPROJECTION_LIMIT_PX) & (depths > 200.) & (depths < 950.)
    return error, valid


class FeatureTracks:
    def __init__(self, intrinsic, step):
        self.intrinsic = intrinsic
        self.max_gap = max(3, 2 * step)
        self.camera = {}
        self.active = []
        self.accepted = []
        self.previous = None
        self.last_id = None
        self.count = 0

    def add(self, frame_id, gray, color, mask, pose):
        rotation = pose[:3, :3].T
        self.camera[frame_id] = (self.intrinsic @ np.c_[rotation, -rotation @ pose[:3, 3]], pose[:3, 3])
        moved = self.advance(frame_id, gray, color, mask)
        self.active = moved
        # Preserve current tracks and seed additional corners away from them.
        if len(self.active)<160 or self.count%3==0:
            seed_mask=mask.copy()
            for track in moved:
                xy=np.rint(track[-1][1]).astype(int)
                cv2.circle(seed_mask,tuple(xy),6,0,-1)
            maximum=max(0,440-len(moved))
            if maximum:
                corners=cv2.goodFeaturesToTrack(gray,maximum,.008,6.,mask=seed_mask,blockSize=5)
                if corners is not None:
                    for pixel in corners[:,0]:
                        self.active.append([self.observation(frame_id,pixel,color)])
        self.previous,self.last_id=gray,frame_id
        self.count+=1

    @staticmethod
    def observation(frame_id, pixel, color):
        x,y=np.rint(pixel).astype(int)
        return frame_id,pixel.copy(),color[y,x,::-1].copy()

    def advance(self, frame_id, gray, color, mask):
        if not self.active:
            return []
        if frame_id-self.last_id > self.max_gap:
            self.finish()
            return []
        old=np.asarray([track[-1][1] for track in self.active],np.float32).reshape(-1,1,2)
        options={"winSize":(19,19),"maxLevel":3}
        new,forward,photo=cv2.calcOpticalFlowPyrLK(self.previous,gray,old,None,**options)
        if new is None:
            self.finish()
            return []
        recovered,backward,_=cv2.calcOpticalFlowPyrLK(gray,self.previous,new,None,**options)
        if recovered is None:
            self.finish()
            return []
        xy=new[:,0]
        h,w=mask.shape
        ix,iy=np.clip(np.rint(xy).astype(int),[0,0],[w-1,h-1]).T
        valid=(forward[:,0]>0)&(backward[:,0]>0)&(photo[:,0]<20.)
        valid&=np.linalg.norm(recovered[:,0]-old[:,0],axis=1)<.85
        valid&=(xy[:,0]>=1)&(xy[:,0]<w-1)&(xy[:,1]>=1)&(xy[:,1]<h-1)&(mask[iy,ix]>0)
        continued=[]
        for track,pixel,keep in zip(self.active,xy,valid):
            if keep:
                track.append(self.observation(frame_id,pixel,color))
            if keep and len(track)<TRACK_LENGTH:
                continued.append(track)
            else:
                self.solve(track)
        return continued

    def finish(self):
        for track in self.active:
            self.solve(track)
        self.active=[]

    def solve(self, track):
        if len(track)<MIN_OBSERVATIONS:
            return
        ids,pixels,colors=zip(*track)
        projections,centers=map(np.array,zip(*(self.camera[i] for i in ids)))
        pixels=np.asarray(pixels)
        minimum=max(MIN_OBSERVATIONS,ceil(len(track)*.58))
        # Compare a small set of wide-baseline pairs, then triangulate from their inliers.
        a,b=np.triu_indices(len(track),k=1)
        baselines=np.linalg.norm(centers[a]-centers[b],axis=1)
        best=None
        for index in np.argsort(-baselines,kind="stable")[:8]:
            if baselines[index]<12.:
                break
            pair=[a[index],b[index]]
            candidate=triangulate(pixels[pair],projections[pair])
            if candidate is None:
                continue
            error,valid=reprojection(candidate,pixels,projections)
            if valid.sum()<minimum:
                continue
            rank=(int(valid.sum()),-float(np.median(error[valid])))
            if best is None or rank>best[0]:
                best=rank,valid
        if best is None:
            return
        valid=best[1]
        point=triangulate(pixels[valid],projections[valid])
        if point is None:
            return
        error,valid=reprojection(point,pixels,projections)
        if valid.sum()<minimum or np.median(error[valid])>1.8:
            return
        rays=point-centers[valid]
        rays/=np.linalg.norm(rays,axis=1)[:,None]
        angle=np.degrees(np.arccos(np.clip(np.min(rays@rays.T),-1.,1.)))
        if angle<MIN_PARALLAX_DEG:
            return
        rgb=np.rint(np.median(np.asarray(colors)[valid],axis=0))
        self.accepted.append((point,rgb,int(valid.sum()),float(np.median(error[valid])),float(angle)))


def collect_tracks(track_sets, origin):
    for tracks in track_sets:
        tracks.finish()
    ordered=sorted(chain.from_iterable(tracks.accepted for tracks in track_sets),
                   key=lambda item:(-item[2],item[3]))
    if not ordered:
        raise ValueError("같은 머리 특징을 세 프레임 이상 확인할 수 없었습니다. 머리 영역과 촬영 중 시점 변화를 확인하세요.")
    points,rgb,counts,errors,angles=map(np.asarray,zip(*ordered))
    delta=points-origin
    keep=(abs(delta[:,0])<155.)&(abs(delta[:,1])<180.)&(delta[:,2]>-120.)&(delta[:,2]<145.)
    if keep.sum()<60:
        raise ValueError("머리 영역에 남은 다중 프레임 특징점이 부족합니다. 다른 녹화나 머리 영역으로 다시 시도하세요.")
    stats={"eligible_tracks":int(keep.sum()),"minimum_observations":MIN_OBSERVATIONS,
           "median_observations":float(np.median(counts[keep])),
           "median_reprojection_px":float(np.median(errors[keep])),
           "minimum_parallax_deg":MIN_PARALLAX_DEG,"median_parallax_deg":float(np.median(angles[keep]))}
    return points[keep],rgb[keep],stats
