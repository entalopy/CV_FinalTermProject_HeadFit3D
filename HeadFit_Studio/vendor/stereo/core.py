"""StereoLab acquisition and calibration. All saved frames are raw, unrectified BGR.
Host grab intervals are not sensor exposure times. Board coordinates are millimetres.
"""
from __future__ import annotations
import csv, hashlib, json, os, queue, threading, time, uuid
from collections import deque
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

PROPS = {n: getattr(cv2, 'CAP_PROP_'+n) for n in
         ('EXPOSURE','AUTO_EXPOSURE','GAIN','BRIGHTNESS','CONTRAST','SATURATION',
          'FOCUS','AUTOFOCUS','AUTO_WB','WB_TEMPERATURE','GAMMA','ZOOM')}

def write_json(path, data):
    path=Path(path); temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)

def quality(frame, roi=(.2,.12,.8,.88)):
    h,w=frame.shape[:2];x1,y1,x2,y2=roi
    crop=frame[max(0,int(y1*h)):min(h,int(y2*h)),max(0,int(x1*w)):min(w,int(x2*w))]
    if crop.size==0: raise ValueError('ROI is empty')
    small=cv2.resize(crop,(320,240)); gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    return {'mean':float(gray.mean()), 'clip_any_pct':float(100*np.mean(small.max(2)>=250)),
            'clip_white_pct':float(100*np.mean(small.min(2)>=250)),
            'dark_pct':float(100*np.mean(gray<=5)),
            'sharpness':float(cv2.Laplacian(gray,cv2.CV_64F).var())}

def board_object(cols, rows, square_mm):
    if not (3<=cols<=20 and 3<=rows<=20 and .1<=square_mm<=200):
        raise ValueError('보정판 입력 범위: 내부 코너 3~20, 칸 크기 0.1~200 mm')
    p=np.zeros((cols*rows,3),np.float32);p[:,:2]=np.mgrid[:cols,:rows].T.reshape(-1,2)*square_mm
    return p

def find_board(frame, cols, rows):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    ok,p=cv2.findChessboardCorners(gray,(cols,rows),cv2.CALIB_CB_ADAPTIVE_THRESH|cv2.CALIB_CB_NORMALIZE_IMAGE|cv2.CALIB_CB_FAST_CHECK)
    if not ok: return None
    return cv2.cornerSubPix(gray,p,(7,7),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,40,.001)).reshape(-1,1,2)

def board_signature(corners,size):
    p=corners.reshape(-1,2)/np.asarray(size)
    area=float(cv2.contourArea(cv2.convexHull(p.astype(np.float32))))
    return [float(p[:,0].mean()),float(p[:,1].mean()),area]

def wait_for_stable_board(worker, cols, rows, cancel, progress=None, settle_s=2., stable_s=1.2, max_wait_s=25., max_motion_px=2.):
    """Require fresh corner observations over time on BOTH cameras, not whole-frame stillness.
    This reduces motion contamination; it does not create hardware synchronization.
    """
    started=time.perf_counter();last_seq=None;anchor=None;since=None;count=0;peak=0.;last_notice=0.
    while time.perf_counter()-started<max_wait_s:
        if cancel.is_set() or worker.stop_event.is_set() or not worker.is_alive():raise ValueError('보정판 촬영 취소/카메라 연결 종료')
        now=time.perf_counter()
        if now-started<settle_s:
            if progress and now-last_notice>.7:progress('보정판을 멈추세요 · 2초 준비 후 좌우 코너 움직임 검사');last_notice=now
            time.sleep(.06);continue
        pair=worker.snapshot()
        if not pair or pair['seq']==last_seq or now-pair['received_monotonic']>2:time.sleep(.06);continue
        last_seq=pair['seq'];corners=[find_board(f,cols,rows) for f in pair['frames']]
        if any(c is None for c in corners):
            anchor=None;since=None;count=0
            if progress and now-last_notice>.7:progress('좌우 코너가 모두 보여야 합니다 · 판 전체가 보이게 멈춰 주세요');last_notice=now
            continue
        if anchor is None:
            anchor=[c.copy() for c in corners];since=pair['received_monotonic'];count=1;peak=0.;continue
        motion=max(float(np.percentile(np.linalg.norm((c-a).reshape(-1,2),axis=1),95)) for c,a in zip(corners,anchor))
        if motion>max_motion_px:
            anchor=[c.copy() for c in corners];since=pair['received_monotonic'];count=1;peak=0.
        else:count+=1;peak=max(peak,motion)
        span=pair['received_monotonic']-since
        if progress and now-last_notice>.7:progress(f'보정판 정지 확인: 코너 이동 {motion:.1f}px / 기준 {max_motion_px:g}px · {span:.1f}/{stable_s:g}초');last_notice=now
        if span>=stable_s and count>=4:
            return pair,corners,{'method':'native-resolution corner stability in both views','settle_s':settle_s,
                'stable_span_s':float(span),'observations':count,'max_corner_displacement_p95_px':peak,
                'threshold_px':max_motion_px,'sensor_synchronization_verified':False}
    raise ValueError('25초 안에 보정판 정지를 확인하지 못했습니다. 판을 받침에 고정하거나 자세를 바꿔 재시도하세요. 저장하지 않았습니다.')

def validate_calibration(d,size):
    for k in ('K1','D1','K2','D2','R','T'):
        if k not in d or not np.isfinite(d[k]).all(): raise ValueError('보정 파일 누락/비정상: '+k)
    for k in ('K1','K2','R'):
        if np.asarray(d[k]).shape!=(3,3): raise ValueError('3×3 행렬 필요: '+k)
    for k in ('K1','K2'):
        if d[k][0,0]<=0 or d[k][1,1]<=0: raise ValueError('잘못된 초점거리')
    if np.asarray(d['T']).size!=3 or np.linalg.norm(d['T'])<=0: raise ValueError('잘못된 기선')
    if not np.allclose(d['R'].T@d['R'],np.eye(3),atol=1e-3) or not np.isclose(np.linalg.det(d['R']),1,atol=1e-3):
        raise ValueError('유효한 회전행렬이 아닙니다')
    if 'image_size' not in d: raise ValueError('image_size 없는 파일입니다. 촬영 크기를 확인해 메타데이터를 추가하세요.')
    if tuple(np.asarray(d['image_size']).ravel().astype(int))!=tuple(size):
        raise ValueError(f'보정 해상도 {d["image_size"]} ≠ 현재 영상 {size}; 자동 스케일하지 않습니다.')

def rectification(d,size):
    validate_calibration(d,size)
    r1,r2,p1,p2,q,_,_=cv2.stereoRectify(d['K1'],d['D1'],d['K2'],d['D2'],size,d['R'],d['T'],alpha=0)
    maps=[cv2.initUndistortRectifyMap(d['K'+str(i)],d['D'+str(i)],r,p,size,cv2.CV_32FC1)
          for i,r,p in [(1,r1,p1),(2,r2,p2)]]
    return maps,(r1,r2,p1,p2,q)

def calibration_solve(samples, size, cols, rows, square_mm):
    """Fit on training pairs only; every fifth capture remains held out."""
    if len(samples)<15: raise ValueError('다양한 자세의 좌우 보정판 15쌍 이상 필요합니다. 권장 25~40쌍.')
    obj=board_object(cols,rows,square_mm)
    train=[s for i,s in enumerate(samples) if i%5!=4]
    hold=[s for i,s in enumerate(samples) if i%5==4]
    original_train=list(train);history=[];excluded=[]
    for iteration in range(4):
        op=[obj.copy() for s in train];a=[s['left'].astype(np.float32) for s in train];b=[s['right'].astype(np.float32) for s in train]
        ret1,k1,d1,_,_=cv2.calibrateCamera(op,a,size,None,None)
        ret2,k2,d2,_,_=cv2.calibrateCamera(op,b,size,None,None)
        result=cv2.stereoCalibrateExtended(op,a,b,k1,d1,k2,d2,size,None,None,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_MAX_ITER,100,1e-7),flags=cv2.CALIB_FIX_INTRINSIC)
        rms,k1,d1,k2,d2,r,t,e,f=result[:9]
        per_rms=np.sqrt(np.mean(np.asarray(result[-1]).reshape(-1,2)**2,axis=1))
        median=np.median(per_rms);mad=np.median(np.abs(per_rms-median));threshold=max(2.,float(median+3*1.4826*mad))
        reject=per_rms>threshold
        rows_rms=[{'id':s['id'],'rms_px':float(v)} for s,v in zip(train,per_rms)]
        can_remove=reject.any() and (~reject).sum()>=12 and iteration<3
        history.append({'iteration':iteration,'threshold_px':threshold,'per_pair':rows_rms,
            'excluded_ids':[s['id'] for s,bad in zip(train,reject) if bad] if can_remove else []})
        if not can_remove:break
        excluded.extend({'id':s['id'],'rms_px':float(v),'threshold_px':threshold} for s,v,bad in zip(train,per_rms,reject) if bad)
        train=[s for s,bad in zip(train,reject) if not bad]
    cal=dict(K1=k1,D1=d1,K2=k2,D2=d2,R=r,T=t,image_size=np.array(size),square_mm=np.array(square_mm),board_inner=np.array([cols,rows]))
    _,(r1,r2,p1,p2,q)=rectification(cal,size)
    errors=[];per=[]
    for s in hold:
        x=cv2.undistortPoints(s['left'],k1,d1,R=r1,P=p1)
        y=cv2.undistortPoints(s['right'],k2,d2,R=r2,P=p2)
        dy=np.abs(x.reshape(-1,2)[:,1]-y.reshape(-1,2)[:,1]);errors.extend(dy.tolist())
        per.append({'id':s['id'],'median_px':float(np.median(dy)),'p95_px':float(np.percentile(dy,95))})
    report={'train_pairs':len(train),'heldout_pairs':len(hold),'mono_rms_px':[float(ret1),float(ret2)],
      'stereo_rms_px':float(rms),'baseline_mm':float(np.linalg.norm(t)),
      'heldout_vertical_median_px':float(np.median(errors)),'heldout_vertical_p95_px':float(np.percentile(errors,95)),
      'heldout_by_pair':per,'train_ids':[s['id'] for s in train],
      'initial_train_ids':[s['id'] for s in original_train],'excluded_training_pairs':excluded,
      'training_filter_history':history,'algorithm':'v1.1 train-only stereo reprojection MAD screening; all fixed holdouts retained',
      'board':{'inner_cols':cols,'inner_rows':rows,'square_mm':square_mm},
      'image_size':list(size),'interpretation':'Internal consistency only; no external dimensional accuracy claim. Holdouts do not enter any fitting.'}
    report['screening_target_met']=report['heldout_vertical_median_px']<=1 and report['heldout_vertical_p95_px']<=2
    return cal,report

class CameraWorker(threading.Thread):
    def __init__(self,left,right,size=(1920,1080),backend='DSHOW',demo=None):
        super().__init__(daemon=True)
        self.indices=[left,right]; self.size=size; self.backend=backend; self.demo=demo
        self.stop_event=threading.Event();self.lock=threading.Lock();self.latest=None
        self.commands=queue.Queue();self.events=queue.Queue();self.properties=[{},{}];self.device_info=[]
        self.recorder=None

    def run(self):
        caps=[];seq=0;arrivals=deque(maxlen=60)
        try:
            for n,i in enumerate(self.indices):
                c=cv2.VideoCapture(str(self.demo[n])) if self.demo else cv2.VideoCapture(i,getattr(cv2,'CAP_'+self.backend))
                caps.append(c)
                if not c.isOpened(): raise RuntimeError(f'카메라 {i} 연결 실패. 다른 카메라 앱을 닫고 인덱스/백엔드를 확인하세요.')
                if not self.demo:
                    c.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
                    c.set(cv2.CAP_PROP_FRAME_WIDTH,self.size[0]);c.set(cv2.CAP_PROP_FRAME_HEIGHT,self.size[1]);c.set(cv2.CAP_PROP_FPS,30)
                self.properties[n]={name:float(c.get(p)) for name,p in PROPS.items()}
                self.device_info.append({'index':i,'backend':c.getBackendName(),'property_readback':dict(self.properties[n])})
            self.events.put(('connected',self.device_info))
            failures=0;last_properties=time.perf_counter()
            while not self.stop_event.is_set():
                while not self.commands.empty():
                    n,name,value=self.commands.get_nowait();p=PROPS[name]
                    before=caps[n].get(p);ok=caps[n].set(p,value) if not self.demo else False;after=caps[n].get(p)
                    self.properties[n][name]=float(after)
                    self.events.put(('control',{'side':n,'property':name,'requested':value,'accepted':bool(ok),
                        'before':float(before),'readback':float(after),'time_utc':datetime.now().astimezone().isoformat(),
                        'meaning':'Driver return/readback, not proof of optical response.'}))
                if time.perf_counter()-last_properties>=2 and not self.demo:
                    self.properties=[{name:float(c.get(prop)) for name,prop in PROPS.items()} for c in caps]
                    last_properties=time.perf_counter()
                ts=[];oks=[]
                for c in caps:
                    t0=time.perf_counter_ns();ok=c.grab();t1=time.perf_counter_ns();ts.append([t0,t1]);oks.append(ok)
                frames=[]
                for c,ok in zip(caps,oks):
                    good,f=c.retrieve() if ok else (False,None);frames.append(f if good else None)
                if any(f is None for f in frames):
                    if self.demo:
                        for c in caps:c.set(cv2.CAP_PROP_POS_FRAMES,0)
                        continue
                    failures+=1
                    if failures>=20: raise RuntimeError('연속 프레임 수신 실패. USB 연결/다른 앱 점유를 확인하세요.')
                    time.sleep(.1);continue
                failures=0
                if frames[0].shape!=frames[1].shape:raise RuntimeError('좌우 실제 해상도가 다릅니다.')
                seq+=1
                arrivals.append(time.perf_counter())
                pair={'seq':seq,'frames':frames,'host_grab_ns':ts,'host_wall_time':datetime.now().astimezone().isoformat(),
                      'received_monotonic':time.perf_counter(),'properties':[dict(p) for p in self.properties],
                      'fps':(len(arrivals)-1)/max(arrivals[-1]-arrivals[0],.001),'device_indices':self.indices,'backend':self.backend,'demo':bool(self.demo)}
                with self.lock:
                    self.latest=pair;recorder=self.recorder
                if recorder is not None:recorder.submit(pair)
                if self.demo: time.sleep(.16)
        except Exception as e: self.events.put(('error',str(e)))
        finally:
            for c in caps:c.release()
            with self.lock:recorder=self.recorder
            if recorder is not None:recorder.stop('camera_stopped')
            self.events.put(('stopped',None))

    def snapshot(self):
        with self.lock:return self.latest

    def set_recorder(self,recorder):
        with self.lock:self.recorder=recorder

class Session:
    def __init__(self, root, metadata):
        self.path=Path(root)/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5])
        self.path.mkdir(parents=True);self.count=0;self.last_seq=None;self.lock=threading.Lock();self.hashes=set()
        self.metadata=metadata
        write_json(self.path/'session.json',dict(metadata,created=datetime.now().astimezone().isoformat(),
          timestamp_semantics='Host grab call intervals only; no hardware synchronization or sensor exposure timestamp.',
          angle_semantics='Optional user-entered angle in degrees; null means not measured. Never an encoder measurement.',format_version=1))

    def save(self,pair,metadata):
        with self.lock:
            if pair['seq']==self.last_seq: raise ValueError('동일 수신 프레임 재저장을 막았습니다. 새 프레임을 기다리세요.')
            hashes=[hashlib.sha256(f.tobytes()).hexdigest() for f in pair['frames']]
            duplicate=tuple(hashes) in self.hashes
            key=f'{self.count+1:05d}';target=self.path/key;temp=self.path/('.pending_'+key+'_'+uuid.uuid4().hex[:8])
            temp.mkdir()
            try:
                for label,frame in zip(('left','right'),pair['frames']):
                    ok,buf=cv2.imencode('.png',frame)
                    if not ok:raise IOError('PNG 인코딩 실패')
                    (temp/(label+'.png')).write_bytes(buf.tobytes())
                files={s:str(Path(key)/(s+'.png')) for s in ('left','right')}
                data={k:v for k,v in pair.items() if k not in ('frames',)}
                data.update(metadata);data.update(id=key,files=files,pixel_sha256=hashes,duplicate_pixels=duplicate,
                    image_size=[pair['frames'][0].shape[1],pair['frames'][0].shape[0]])
                write_json(temp/'pair.json',data);os.replace(temp,target)
                self.count+=1;self.last_seq=pair['seq'];self.hashes.add(tuple(hashes))
                # Pair directories are authoritative; index can always be rebuilt.
                try:
                    with (self.path/'pairs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
                except OSError as exc:data['index_warning']=str(exc)
            except Exception:
                # Preserve a failed staging directory for diagnosis; never publish half a pair.
                raise
            return data

    def export(self):
        rows=[json.loads(p.read_text(encoding='utf-8')) for p in sorted(self.path.glob('[0-9]*/pair.json'))]
        fields=['id','kind','angle_deg_manual','height_ring','condition','subject','left','right','host_wall_time','duplicate_pixels']
        for mono,name in [(True,'mono_left.csv'),(False,'stereo_pairs.csv')]:
            with (self.path/name).open('w',encoding='utf-8-sig',newline='') as f:
                wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
                for r in rows:
                    if r.get('kind')!='experiment':continue
                    x={k:r.get(k,'') for k in fields};x['left']=r['files']['left'];x['right']='' if mono else r['files']['right'];wr.writerow(x)
        return len([r for r in rows if r.get('kind')=='experiment'])
