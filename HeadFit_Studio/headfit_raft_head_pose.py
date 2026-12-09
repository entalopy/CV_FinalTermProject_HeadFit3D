"""Refine camera-to-head translations with tracked stereo surface landmarks."""

from collections import Counter

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation


def tracking_image(image):
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    # Suppress a common row-intensity component before matching. RGB output
    # still comes from the recorded left image.
    row = np.median(gray,axis=1).astype(np.float32)
    smooth = cv2.GaussianBlur(row[:,None],(1,0),sigmaX=0,sigmaY=9).ravel()
    normalized = np.clip(gray.astype(np.float32)-(row-smooth)[:,None],0,255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.5,tileGridSize=(12,8)).apply(normalized)


def surface_pixels(depth,k,xy):
    u,v = np.rint(xy).astype(int).T
    h,w = depth.shape
    inside = (u>=1)&(u<w-1)&(v>=1)&(v<h-1)
    u,v = np.clip(u,1,w-2),np.clip(v,1,h-2)
    samples = np.stack([depth[v,u],depth[v-1,u],depth[v+1,u],depth[v,u-1],depth[v,u+1]],axis=1)
    valid = inside & (samples.min(axis=1)>0) & (np.ptp(samples,axis=1)<9)
    z = samples[:,0]
    xyz = np.c_[(xy[:,0]-k[0,2])*z/k[0,0],(xy[:,1]-k[1,2])*z/k[1,1],z]
    return xyz,valid


def flow_matches(a,b,points,initial=None):
    params = {"winSize":(27,27),"maxLevel":3}
    flags = cv2.OPTFLOW_USE_INITIAL_FLOW if initial is not None else 0
    right,status,error = cv2.calcOpticalFlowPyrLK(a,b,points,initial,flags=flags,**params)
    if right is None:
        return np.empty((0,2)),np.empty((0,2))
    left,reverse,_ = cv2.calcOpticalFlowPyrLK(b,a,right,points.copy() if flags else None,flags=flags,**params)
    if left is None:
        return np.empty((0,2)),np.empty((0,2))
    valid = (status[:,0]>0)&(reverse[:,0]>0)&(np.linalg.norm(left[:,0]-points[:,0],axis=1)<.85)&(error[:,0]<20)
    return points[valid,0],right[valid,0]


def head_poses(images,depths,intrinsics,poses,ids):
    """Anchor at a real view and fit a graph of pairwise 3D feature offsets."""
    from headfit_stereo import mutual
    count = len(poses)
    seeds = []
    for image,depth in zip(images,depths):
        mask = cv2.erode((depth>0).astype(np.uint8),np.ones((5,5),np.uint8))
        seeds.append(cv2.goodFeaturesToTrack(image,1000,.004,6,mask=mask,blockSize=5))
    edges,tests = [],[]
    featured = {}
    sift = cv2.SIFT_create(2200,contrastThreshold=.007)
    rotations = poses[:,:3,:3]
    loop_attempts,loop_edges = 0,0

    def sift_frame(j):
        if j not in featured:
            mask = cv2.erode((depths[j]>0).astype(np.uint8),np.ones((5,5),np.uint8))
            kp,des = sift.detectAndCompute(images[j],mask)
            featured[j] = np.array([p.pt for p in kp],dtype=np.float32).reshape(-1,2),des
        return featured[j]

    def add_edge(i,j,a,b,loop=False):
        if len(a)<14:
            return False
        x,valid_x = surface_pixels(depths[i],intrinsics[i],a)
        y,valid_y = surface_pixels(depths[j],intrinsics[j],b)
        keep = valid_x & valid_y
        diffs = x@rotations[i].T-y@rotations[j].T
        if keep.sum()<14:
            return False
        center = np.median(diffs[keep],axis=0)
        distance = np.linalg.norm(diffs-center,axis=1)
        good = keep & (distance<max(7.,min(16., 2.8*np.median(distance[keep]))))
        chosen = np.flatnonzero(good)
        if len(chosen)<max(12,.48*keep.sum()) or (loop and np.linalg.norm(np.ptp(a[chosen],axis=0))<45):
            return False
        # The holdout correspondences are left out of offset estimation.
        train = np.delete(chosen,np.arange(0,len(chosen),5))
        test = chosen[::5]
        offset = np.median(diffs[train],axis=0)
        weight = min(3.5,np.sqrt(len(train)/10)) / max(1.,np.median(distance[train])/4)
        fit,rv,tv,inliers = cv2.solvePnPRansac(x[train],b[train],intrinsics[j],None,
                              iterationsCount=110,reprojectionError=3.5,confidence=.99,flags=cv2.SOLVEPNP_EPNP)
        if not fit or inliers is None or len(inliers)<max(8,.35*len(train)):
            return False
        edges.append((i,j,offset,weight))
        tests.append((i,j,x[test],y[test],b[test],len(train),len(inliers),loop))
        return True

    for i in range(count):
        if seeds[i] is None:
            continue
        for gap in (1,2,4,7,11):
            j = i+gap
            if j>=count or ids[j]-ids[i]>gap+3:
                continue
            a,b = flow_matches(images[i],images[j],seeds[i])
            add_edge(i,j,a,b)
    # A loop requires verified head matches. A similar frame angle alone
    # cannot close it or force an incomplete rotation to 360 degrees.
    end_window = max(3,min(28,count//5))
    if count>=30:
        for i in range(0,end_window,3):
            for j in range(count-end_window,count,2):
                angle = Rotation.from_matrix(rotations[j].T@rotations[i]).magnitude()
                if angle>np.deg2rad(35):
                    continue
                loop_attempts += 1
                a,da = sift_frame(i)
                b,db = sift_frame(j)
                u,v = mutual(da,db).T
                if add_edge(i,j,a[u],b[v],loop=True):
                    loop_edges += 1
    def solve_offsets(initial):
        if len(edges)<count-1:
            raise ValueError("두상에서 측정한 시점 간 대응점이 부족합니다.")
        src,dst,offset,weights = (np.asarray(values) for values in zip(*edges))
        src,dst = src.astype(int),dst.astype(int)
        degree = Counter(np.r_[src,dst])
        connected = {0}
        while True:
            more = connected | {int(j) for i,j in zip(src,dst) if i in connected}
            more |= {int(i) for i,j in zip(src,dst) if j in connected}
            if more==connected:
                break
            connected = more
        edge_ids = np.isin(src,list(connected)) & np.isin(dst,list(connected))
        src,dst,offset,weights = src[edge_ids],dst[edge_ids],offset[edge_ids],weights[edge_ids]
        if len(connected)<max(8,.8*count):
            raise ValueError("두상 대응 그래프가 끊겨 전체 표면을 정합할 수 없습니다.")
        row = np.repeat(np.arange(len(src))*3,3)+np.tile(np.arange(3),len(src))
        col_a = np.repeat(src*3,3)+np.tile(np.arange(3),len(src))
        col_b = np.repeat(dst*3,3)+np.tile(np.arange(3),len(src))
        w = np.repeat(weights,3)
        matrix = coo_matrix((np.r_[-w,w],(np.r_[row,row],np.r_[col_a,col_b])),
                            shape=(len(src)*3,count*3)).tocsr()[:,3:]
        target = (offset*weights[:,None]).ravel()
        original = initial[:,:3,3]
        start = (original-original[0]).ravel()[3:]
        fit = least_squares(lambda t:matrix@t-target,start,jac=lambda _:matrix.copy(),
                            loss="soft_l1",f_scale=6.,max_nfev=100,ftol=1e-7)
        out = initial.copy()
        out[:,:3,3] = original[0]+np.r_[np.zeros(3),fit.x].reshape(-1,3)
        return out,connected,degree

    out,connected,degree = solve_offsets(poses)
    verified_loops = {(i,j) for i,j,*_,loop in tests if loop}
    for i in range(0,end_window,3):
        if i not in connected or seeds[i] is None:
            continue
        for j in range(count-end_window,count,2):
            if j not in connected or j-i<count*.6 or (i,j) in verified_loops:
                continue
            angle = Rotation.from_matrix(rotations[j].T@rotations[i]).magnitude()
            if angle>np.deg2rad(27):
                continue
            pixels = seeds[i][:,0]
            x,valid = surface_pixels(depths[i],intrinsics[i],pixels)
            xyz = (x@rotations[i].T+out[i,:3,3]-out[j,:3,3])@rotations[j]
            pp = xyz @ intrinsics[j].T
            uv = (pp[:,:2]/np.maximum(pp[:,2:],1.)).astype(np.float32)
            h,w = depths[j].shape
            valid &= (pp[:,2]>0)&(uv[:,0]>10)&(uv[:,0]<w-10)&(uv[:,1]>10)&(uv[:,1]<h-10)
            if valid.sum()<30:
                continue
            loop_attempts += 1
            a,b = flow_matches(images[i],images[j],seeds[i][valid],uv[valid,None,:].copy())
            if add_edge(i,j,a,b,loop=True):
                loop_edges += 1
    if loop_edges>len(verified_loops):
        out,connected,degree = solve_offsets(out)
    aggregate = {"before":[],"after":[],"closure_before":[],"closure_after":[]}
    for i,j,x,y,b,total,inliers,loop in tests:
        if i not in connected or j not in connected:
            continue
        for label,transforms in (("before",poses),("after",out)):
            world = x@rotations[i].T+transforms[i,:3,3]
            xyz = (world-transforms[j,:3,3])@rotations[j]
            projected = xyz@intrinsics[j].T
            pixel_error = np.linalg.norm(projected[:,:2]/np.maximum(projected[:,2:],1.)-b,axis=1)
            error = np.c_[pixel_error,np.linalg.norm(xyz-y,axis=1)]
            aggregate[label].append(error)
            if loop:
                aggregate["closure_"+label].append(error)
    stats = {key:np.percentile(np.vstack(values),[50,95],axis=0).tolist() if values else None
             for key,values in aggregate.items()}
    stats.update(local_edges=len(edges)-loop_edges,closure_edges=loop_edges,closure_attempts=loop_attempts,
                 connected_frames=len(connected),inliers=int(sum(t[6] for t in tests)),
                 ransac_candidates=int(sum(t[5] for t in tests)),
                 pose_support=[degree.get(i,0) for i in range(count)],
                 residual_columns=["px","mm"])
    return out,np.isin(np.arange(count),list(connected)),stats
