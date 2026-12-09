"""Offline AR compositor for the calibrated 2026-11-27 D455 head capture.

Reuses optimized camera-to-world poses, not face detection or arbitrary-video tracking.
CAD mm -> reconstructed scan metres -> reconstruction world -> camera -> image.
Software z-buffer with perspective-correct depth, smooth lighting and measured-depth occlusion.
"""
from pathlib import Path
import argparse, hashlib, json, subprocess, sys
import cv2
import numpy as np
import trimesh
from numba import njit
from scipy.spatial.transform import Rotation, Slerp

APP=Path(__file__).resolve().parent
ROOT=APP.parent.parent
DATA=ROOT/'work/reconstruction/latest'
TRAJECTORY=ROOT/'work/reconstruction/poses_subject/optimized.npz'
VIDEO=APP.parent/'D455Recorder/recordings/head_20261127_190929_829923/color.mp4'
COLORS={'road':np.array([.24,.78,.62]),'aero':np.array([.29,.51,.94]),'urban':np.array([.94,.57,.22])}


def cad_to_world(vertices):
    scan=np.asarray(vertices)[:,[0,2,1]]*np.array([1,1,-1])/1000
    return scan*np.array([-1,-1,1])+np.array([-.02,-.035,.42])


def interpolate_poses(indices,poses,timestamps):
    times=np.asarray(timestamps,dtype=float);times=(times-times[0])/1000
    keytimes=times[indices]
    if np.any(np.diff(keytimes)<=0):raise ValueError('Pose timestamps must increase')
    query=np.clip(times,keytimes[0],keytimes[-1])
    result=np.repeat(np.eye(4)[None],len(times),axis=0)
    result[:,:3,:3]=Slerp(keytimes,Rotation.from_matrix(poses[:,:3,:3]))(query).as_matrix()
    for axis in range(3):result[:,axis,3]=np.interp(query,keytimes,poses[:,axis,3])
    return result


@njit(cache=True)
def rasterize(vertices,faces,normals,color,fx,fy,cx,cy,buffer,rgb):
    height,width=buffer.shape
    for f in faces:
        p=vertices[f]
        if np.min(p[:,2])<=.03:continue
        xx=p[:,0]/p[:,2]*fx+cx;yy=p[:,1]/p[:,2]*fy+cy
        xmin=max(0,int(np.floor(np.min(xx))));xmax=min(width-1,int(np.ceil(np.max(xx))))
        ymin=max(0,int(np.floor(np.min(yy))));ymax=min(height-1,int(np.ceil(np.max(yy))))
        den=(yy[1]-yy[2])*(xx[0]-xx[2])+(xx[2]-xx[1])*(yy[0]-yy[2])
        if abs(den)<1e-8:continue
        for y in range(ymin,ymax+1):
            for x in range(xmin,xmax+1):
                a=((yy[1]-yy[2])*(x+.5-xx[2])+(xx[2]-xx[1])*(y+.5-yy[2]))/den
                b=((yy[2]-yy[0])*(x+.5-xx[2])+(xx[0]-xx[2])*(y+.5-yy[2]))/den
                c=1-a-b
                if min(a,b,c)<-1e-6:continue
                invz=a/p[0,2]+b/p[1,2]+c/p[2,2];z=1/invz
                if z>=buffer[y,x]:continue
                n=(a*normals[f[0]]/p[0,2]+b*normals[f[1]]/p[1,2]+c*normals[f[2]]/p[2,2])/invz
                n=n/max(np.sqrt(np.sum(n*n)),1e-10)
                # Camera-space light: above-left, toward camera. Two-sided material.
                diffuse=abs(-.35*n[0]-.45*n[1]-.82*n[2])
                highlight=abs(-.19*n[0]-.24*n[1]-.952*n[2])**34*.24
                shade=.40+.60*diffuse
                for k in range(3):rgb[y,x,k]=min(1.,color[k]*shade+highlight)*255
                buffer[y,x]=z


def load_geometry(folder):
    record=json.loads((folder/'parameters.json').read_text(encoding='utf-8'))
    if record.get('status')!='complete':raise ValueError('CAD export is incomplete')
    expected=hashlib.sha256((APP/'assets/head_scan_meters.ply').read_bytes()).hexdigest()
    if record['source_sha256']!=expected:
        raise ValueError('AR 궤적은 이번 원본 머리 스캔 전용입니다. 다른 스캔에는 새 정합이 필요합니다.')
    style=record['design']['style'];items=[]
    for name,color in [('liner_concept',np.array([.15,.17,.19])),('helmet_shell',COLORS[style])]:
        mesh=trimesh.load_mesh(folder/f'{name}.stl',process=True)
        if len(mesh.faces)>18000:mesh=mesh.simplify_quadric_decimation(face_count=18000)
        # Keep smooth normals in CAD coordinates, then rotate with the same rigid axes.
        normals=np.asarray(mesh.vertex_normals)[:,[0,2,1]]*np.array([-1,-1,-1])
        items.append((cad_to_world(mesh.vertices),np.asarray(mesh.faces),normals,color))
    return style,items,record


def composite(frame,depth,pose,geometry,meta,alpha=1.):
    h,w=frame.shape[:2]
    zbuffer=np.full((h,w),np.inf);rgb=np.zeros((h,w,3),np.float64)
    for world,faces,normals,color in geometry:
        camera=(world-pose[:3,3])@pose[:3,:3]
        camera_normals=normals@pose[:3,:3]
        rasterize(camera,faces,camera_normals,color,meta['fx'],meta['fy'],meta['cx'],meta['cy'],zbuffer,rgb)
    rendered=np.isfinite(zbuffer)
    # 10 mm depth tolerance avoids turning depth noise into pinholes on the shell.
    occluded=(depth>0)&(depth+.010<zbuffer)
    mask=rendered&~occluded
    weight=mask.astype(np.float32)*alpha
    # Blur only the silhouette for subpixel edge blending, preserve interior colour.
    edge=cv2.GaussianBlur(weight,(3,3),.55)
    weight=np.where(mask,edge,0)[...,None]
    out=np.clip(frame*(1-weight)+rgb[:,:,::-1]*weight,0,255).astype(np.uint8)
    return out,{'rendered_pixels':int(rendered.sum()),'visible_pixels':int(mask.sum()),
                'depth_occluded_pixels':int((rendered&occluded).sum())}


class VideoOutput:
    def __init__(self,path,w,h,fps):
        import imageio_ffmpeg
        self.path=path
        self.logfile=path.with_suffix('.encoder.log').open('wb')
        self.process=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error',
            '-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),
            '-i','-','-an','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p',
            '-movflags','+faststart','-n',str(path)],stdin=subprocess.PIPE,stderr=self.logfile,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    def write(self,frame):self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
    def close(self):
        if self.process.stdin and not self.process.stdin.closed:self.process.stdin.close()
        code=self.process.wait();self.logfile.close()
        if code:raise RuntimeError(f'Video encoding failed: {self.path}')


def label(frame,text):
    out=frame.copy();cv2.rectangle(out,(0,0),(out.shape[1],30),(23,29,37),-1)
    cv2.putText(out,text,(12,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(235,241,248),1,cv2.LINE_AA)
    return out


def verify_video(path,expected,fps):
    cap=cv2.VideoCapture(str(path));count=0;size=None
    if not cap.isOpened():raise RuntimeError(f'Cannot decode {path}')
    actual_fps=cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok,frame=cap.read()
        if not ok:break
        count+=1;size=list(frame.shape[:2][::-1])
    cap.release()
    if count!=expected or abs(actual_fps-fps)>.01:raise RuntimeError('Encoded frame count/fps mismatch')
    return {'frames_decoded':count,'fps':actual_fps,'size':size,'duration_seconds':count/fps,
            'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def run(design_folders,output,preview_only=False,log=print):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    meta=json.loads((DATA/'frames.json').read_text(encoding='utf-8'))
    tr=np.load(TRAJECTORY);n=len(meta['frames'])
    poses=interpolate_poses(tr['indices'],tr['poses'],[x['timestamp_ms'] for x in meta['frames']])
    designs=[load_geometry(Path(folder)) for folder in design_folders]
    cap=cv2.VideoCapture(str(VIDEO));fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=n:
        raise ValueError('원본 영상과 RGB-D 프레임 수가 일치하지 않습니다.')
    if fps<=0:raise ValueError('Invalid source video fps')
    snapshots=set(np.linspace(0,n-1,12).astype(int));sheets={key:[] for key,_,_ in designs}
    writers={};stats={key:[] for key,_,_ in designs};four=None
    try:
        if not preview_only:
            writers={key:VideoOutput(output/f'helmet_AR_{key}.mp4',meta['width'],meta['height'],fps) for key,_,_ in designs}
            if len(designs)==3:four=VideoOutput(output/'helmet_AR_comparison.mp4',meta['width']*2,meta['height']*2,fps)
        for i in range(n):
            ok,frame=cap.read()
            if not ok:raise RuntimeError(f'Missing source frame {i}')
            if preview_only and i not in snapshots:continue
            depth=cv2.imread(str(DATA/f'depth_{i:04d}.png'),cv2.IMREAD_UNCHANGED)
            if depth is None:raise RuntimeError(f'Missing aligned depth frame {i}')
            depth=depth.astype(np.float64)*meta['depth_scale'];rendered=[]
            for key,geometry,record in designs:
                overlay,info=composite(frame,depth,poses[i],geometry,meta)
                stats[key].append({'frame':i,**info})
                tile=label(overlay,key.upper()+' | AR concept')
                if not preview_only:writers[key].write(tile)
                rendered.append(tile)
                if i in snapshots:
                    sheets[key].append(cv2.resize(label(overlay,f'{key.upper()} | frame {i}'),(320,240)))
                    cv2.imwrite(str(output/f'{key}_frame_{i:04d}.jpg'),overlay)
            if four:
                four.write(np.vstack([np.hstack([label(frame,'ORIGINAL'),rendered[0]]),np.hstack(rendered[1:])]))
            if i%40==0:log(f'AR 합성 {i+1}/{n} 프레임',flush=True)
    finally:
        cap.release()
        for writer in writers.values():writer.close()
        if four:four.close()
    for key,tiles in sheets.items():
        sheet=np.vstack([np.hstack(tiles[j:j+4]) for j in range(0,len(tiles),4)])
        cv2.imwrite(str(output/f'contact_{key}.jpg'),sheet)
    validation={p.name:verify_video(p,n,fps) for p in output.glob('*.mp4')}
    report={'status':'preview' if preview_only else 'complete','source_video':str(VIDEO),
        'source_video_sha256':hashlib.sha256(VIDEO.read_bytes()).hexdigest(),
        'trajectory':str(TRAJECTORY),'trajectory_sha256':hashlib.sha256(TRAJECTORY.read_bytes()).hexdigest(),
        'source_frames':n,'fps':fps,'pose_samples':len(tr['indices']),
        'pose_method':'Optimized RGB-D camera-to-world poses; SO(3) Slerp and linear translation between samples; last frame holds final pose.',
        'projection':'Pinhole matching reconstruction; lens distortion is not additionally corrected.',
        'occlusion':'Aligned measured depth, 10 mm tolerance; zero/missing depth gives no occlusion.',
        'designs':{key:record['design'] for key,_,record in designs},'video_validation':validation,
        'per_frame_visibility':stats,'limitations':['Offline playback, not live AR.','Tracking and scan errors remain.',
         '400 frames at the original MP4 playback rate, no audio.','Lighting is synthetic; no real-world shadow simulation.']}
    (output/'ar_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    log('AR 완료: '+str(output),flush=True)
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--design',nargs='+',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--preview-only',action='store_true')
    args=ap.parse_args();run(args.design,args.output,args.preview_only)
