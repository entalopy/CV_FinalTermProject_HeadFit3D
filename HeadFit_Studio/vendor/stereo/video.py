"""Paired lossless acquisition. Index alignment is not exposure synchronization."""
import csv, hashlib, json, os, queue, shutil, threading, time, uuid
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from .core import write_json, Session

class StereoRecorder(threading.Thread):
    def __init__(self, root, size, fps, metadata, calibration=None, queue_size=8, min_free_bytes=512*1024**2):
        super().__init__(daemon=False)
        if not (1<=fps<=120):raise ValueError('수신 FPS가 안정된 뒤 녹화를 시작하세요.')
        self.path=Path(root)/('video_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5])
        self.path.mkdir(parents=True);self.size=tuple(size);self.fps=float(fps);self.min_free_bytes=min_free_bytes
        self.queue=queue.Queue(maxsize=queue_size);self.lock=threading.Lock();self.stop_event=threading.Event();self.done=threading.Event()
        self.started=time.perf_counter();self.written=0;self.accepted=0;self.dropped=0;self.last_seq=None;self.error=None;self.phase='파일 준비'
        self.reason='user_stop';self.drop_events=[];self.first_time=None;self.last_time=None;self.result=None
        self.info=dict(metadata,format_version=1,created=datetime.now().astimezone().isoformat(),
            status='recording',complete=False,codec='FFV1',container='AVI',image_size=list(size),nominal_video_fps=self.fps,
            angle_deg_manual=None,angle_status='not_measured',uniform_rotation_assumed=False,
            cropped=False,overlays_burned_in=False,rectified=False,sensor_synchronization_verified=False,
            timing='Video uses constant nominal FPS without padding or duplicated frames. frames.jsonl/timestamps.csv preserve actual host receipt/grab times. These are not sensor exposure timestamps.')
        if calibration is not None:
            np.savez(self.path/'calibration.npz',**calibration)
            self.info['calibration_snapshot_sha256']=hashlib.sha256((self.path/'calibration.npz').read_bytes()).hexdigest()
        write_json(self.path/'recording.json',self.info)

    def submit(self,pair):
        with self.lock:
            if self.stop_event.is_set() or self.done.is_set():return False
            if self.last_seq is not None and pair['seq']<=self.last_seq:return False
            self.last_seq=pair['seq']
            if self.queue.full():
                self.dropped+=1;self.drop_events.append({'capture_seq':pair['seq'],'reason':'encoder_queue_full','host_wall_time':pair.get('host_wall_time')});return False
            # Own buffers: the acquisition thread can continue independently.
            item={k:v for k,v in pair.items() if k!='frames'};item['frames']=[f.copy() for f in pair['frames']]
            self.queue.put_nowait(item);self.accepted+=1;return True

    def stop(self,reason='user_stop'):
        with self.lock:
            if not self.stop_event.is_set():self.reason=reason
            self.stop_event.set()

    def run(self):
        writers=[];first_hashes=None;last_hashes=None
        try:
            if shutil.disk_usage(self.path).free<self.min_free_bytes:raise IOError('저장 공간이 부족합니다.')
            for side in ['left','right']:
                writer=cv2.VideoWriter(str(self.path/(side+'.partial.avi')),cv2.CAP_FFMPEG,cv2.VideoWriter_fourcc(*'FFV1'),self.fps,self.size)
                writers.append(writer)
                if not writer.isOpened():raise IOError('무손실 AVI 인코더를 열지 못했습니다: '+side)
            self.phase='녹화 중'
            with (self.path/'frames.jsonl').open('w',encoding='utf-8') as jf,(self.path/'timestamps.csv').open('w',encoding='utf-8-sig',newline='') as tf:
                fields=['video_frame_index','capture_seq','host_elapsed_s','host_wall_time','left_grab_start_ns','left_grab_end_ns','right_grab_start_ns','right_grab_end_ns']
                table=csv.DictWriter(tf,fieldnames=fields);table.writeheader()
                while not self.stop_event.is_set() or not self.queue.empty():
                    try:p=self.queue.get(timeout=.1)
                    except queue.Empty:continue
                    frames=p['frames']
                    if len(frames)!=2 or any(f.dtype!=np.uint8 or f.shape!=(self.size[1],self.size[0],3) for f in frames):raise ValueError('녹화 중 좌우 영상 크기/형식이 바뀌었습니다.')
                    if self.written%10==0 and shutil.disk_usage(self.path).free<self.min_free_bytes:raise IOError('저장 공간 부족으로 녹화를 중단했습니다.')
                    hashes=[hashlib.sha256(f.tobytes()).hexdigest() for f in frames]
                    for w,f in zip(writers,frames):w.write(f)
                    if self.first_time is None:self.first_time=p['received_monotonic'];first_hashes=hashes
                    self.last_time=p['received_monotonic'];last_hashes=hashes
                    elapsed=self.last_time-self.first_time
                    data={k:v for k,v in p.items() if k!='frames'}
                    data.update(video_frame_index=self.written,capture_seq=p['seq'],host_elapsed_s=elapsed,pixel_sha256=hashes,angle_deg_manual=None)
                    jf.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n');jf.flush()
                    ts=p['host_grab_ns'];table.writerow(dict(video_frame_index=self.written,capture_seq=p['seq'],host_elapsed_s=elapsed,
                        host_wall_time=p['host_wall_time'],left_grab_start_ns=ts[0][0],left_grab_end_ns=ts[0][1],right_grab_start_ns=ts[1][0],right_grab_end_ns=ts[1][1]));tf.flush()
                    self.written+=1
            self.phase='파일 마무리·검증'
            for w in writers:w.release()
            writers=[]
            if self.written==0:raise IOError('저장된 프레임이 없습니다.')
            # Check both container counts and first/last decoded pixels against source hashes.
            checks=[]
            for n,side in enumerate(['left','right']):
                cap=cv2.VideoCapture(str(self.path/(side+'.partial.avi')))
                try:
                    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    if not cap.isOpened() or count!=self.written:raise IOError(f'{side} 파일 프레임 수 불일치: {count}/{self.written}')
                    for index,expected in [(0,first_hashes[n]),(self.written-1,last_hashes[n])]:
                        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,f=cap.read()
                        if not ok or hashlib.sha256(f.tobytes()).hexdigest()!=expected:raise IOError(f'{side} 프레임 {index} 무손실 재읽기 검증 실패')
                    checks.append({'side':side,'container_frames':count,'first_last_pixel_hash_match':True})
                finally:cap.release()
            for side in ['left','right']:os.replace(self.path/(side+'.partial.avi'),self.path/(side+'.avi'))
            elapsed=max(0,self.last_time-self.first_time)
            self.info.update(status='complete',complete=True,frames_per_video=self.written,accepted_pairs=self.accepted,dropped_pairs=self.dropped,
                stop_reason=self.reason,host_span_s=elapsed,observed_saved_fps=(self.written-1)/elapsed if elapsed else None,
                verification=checks,verification_scope='Container frame counts plus first/last source pixel hashes; not a full decode of every frame.',
                files={'left':'left.avi','right':'right.avi','timestamps':'timestamps.csv','frame_metadata':'frames.jsonl'})
            self.result=dict(self.info);self.phase='저장 완료'
        except Exception as exc:
            self.error=str(exc);self.phase='녹화 오류';self.info.update(status='incomplete',complete=False,error=self.error,frames_attempted=self.written,accepted_pairs=self.accepted,dropped_pairs=self.dropped,stop_reason=self.reason)
        finally:
            self.stop_event.set()
            for w in writers:w.release()
            try:
                write_json(self.path/'recording.json',self.info)
                write_json(self.path/'dropped_pairs.json',self.drop_events)
            except Exception as exc:
                self.error=(self.error+'; ' if self.error else '')+'마지막 기록 저장 실패: '+str(exc);self.result=None;self.phase='녹화 오류'
            self.done.set()

class RecordingReader:
    def __init__(self,path):
        self.path=Path(path);self.info=json.loads((self.path/'recording.json').read_text(encoding='utf-8'))
        if not self.info.get('complete'):raise ValueError('완료되지 않은 녹화입니다. 원본을 보존하고 파일 복구/진단이 필요합니다.')
        self.rows=[json.loads(line) for line in (self.path/'frames.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        if len(self.rows)!=self.info['frames_per_video']:raise ValueError('영상과 프레임 목록 길이가 다릅니다.')
        self.caps=[];self.session=None;self.selected=set()
        try:
            for side in ['left','right']:
                cap=cv2.VideoCapture(str(self.path/(side+'.avi')));self.caps.append(cap)
                if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=len(self.rows):raise ValueError('좌우 영상 파일의 프레임 수가 다릅니다.')
        except Exception:self.close();raise

    def read(self,index):
        index=int(index)
        if not 0<=index<len(self.rows):raise ValueError('프레임 번호 범위 밖입니다.')
        frames=[]
        for side,cap in enumerate(self.caps):
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=index:cap.set(cv2.CAP_PROP_POS_FRAMES,index)
            ok,f=cap.read()
            if not ok:raise IOError(f'프레임 {index} 디코딩 실패')
            if hashlib.sha256(f.tobytes()).hexdigest()!=self.rows[index]['pixel_sha256'][side]:raise IOError(f'프레임 {index} 원본 픽셀 해시 불일치')
            frames.append(f)
        return frames

    def save(self,index):
        index=int(index)
        if index in self.selected:raise ValueError('이미 선택한 프레임입니다.')
        frames=self.read(index);row=dict(self.rows[index],frames=frames)
        if self.session is None:
            self.session=Session(self.path/'selected_pairs',{'source_recording':str(self.path),'selection':'manual frame index','angle_semantics':'not_measured'})
            if (self.path/'calibration.npz').exists():shutil.copy2(self.path/'calibration.npz',self.session.path/'calibration.npz')
        d=self.session.save(row,dict(kind='experiment',angle_deg_manual=None,angle_status='not_measured',
            source_recording=str(self.path),source_video_frame_index=index,subject=self.info.get('subject'),condition=self.info.get('condition'),height_ring=self.info.get('height_ring')))
        self.selected.add(index);self.session.export();return d

    def close(self):
        for cap in self.caps:cap.release()
        self.caps=[]

class FramePicker:
    def __init__(self,root,path):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image,ImageTk
        self.reader=RecordingReader(path);self.Image=Image;self.ImageTk=ImageTk
        self.win=tk.Toplevel(root);self.win.title('StereoLab · 녹화에서 좌우 프레임 선택');self.win.geometry('1160x650')
        self.win.protocol('WM_DELETE_WINDOW',self.close);self.photos=[None,None];self.current=0
        self.status=tk.StringVar(value='');self.index=tk.IntVar(value=0)
        ttk.Label(self.win,text='같은 번호의 좌우 원본을 확인하고 선택하세요. 각도는 미측정으로 저장합니다.',font=('맑은 고딕',12)).pack(pady=8)
        pane=ttk.Frame(self.win);pane.pack(fill='both',expand=True);pane.columnconfigure(0,weight=1);pane.columnconfigure(1,weight=1);pane.rowconfigure(0,weight=1)
        self.views=[]
        for i in range(2):
            c=tk.Canvas(pane,bg='#132432',height=330,highlightthickness=0);c.grid(row=0,column=i,sticky='nsew',padx=4);self.views.append(c)
        self.slider=tk.Scale(self.win,from_=0,to=len(self.reader.rows)-1,orient='horizontal',variable=self.index,command=self.schedule_show);self.slider.pack(fill='x',padx=15)
        row=ttk.Frame(self.win);row.pack(pady=6)
        for label,delta in [('−5',-5),('이전',-1),('다음',1),('+5',5)]:ttk.Button(row,text=label,command=lambda d=delta:self.index.set(max(0,min(len(self.reader.rows)-1,self.index.get()+d)))).pack(side='left',padx=3)
        ttk.Button(row,text='이 좌우 쌍을 PNG로 저장',command=self.save).pack(side='left',padx=15)
        ttk.Button(row,text='선택 폴더 열기',command=self.open_selected).pack(side='left')
        ttk.Label(self.win,textvariable=self.status,wraplength=1100).pack(pady=8)
        self.pending=None;self.index.trace_add('write',lambda *a:self.schedule_show());self.win.after(100,self.show)

    def schedule_show(self,*args):
        if self.pending:self.win.after_cancel(self.pending)
        self.pending=self.win.after(120,self.show)

    def show(self):
        self.pending=None
        try:
            idx=self.index.get();frames=self.reader.read(idx);self.current=idx
            for n,(f,c) in enumerate(zip(frames,self.views)):
                h,w=f.shape[:2];scale=min(max(c.winfo_width(),20)/w,max(c.winfo_height(),20)/h)
                f=cv2.resize(f,(max(1,int(w*scale)),max(1,int(h*scale))))
                self.photos[n]=self.ImageTk.PhotoImage(self.Image.fromarray(cv2.cvtColor(f,cv2.COLOR_BGR2RGB)))
                c.delete('all');c.create_image(c.winfo_width()/2,c.winfo_height()/2,image=self.photos[n])
            row=self.reader.rows[idx];self.status.set(f'프레임 {idx}/{len(self.reader.rows)-1} · 실제 수신 경과 {row["host_elapsed_s"]:.2f}초 · 선택 {len(self.reader.selected)}쌍 · 원본 픽셀 해시 확인')
        except Exception as exc:self.status.set(str(exc))

    def save(self):
        try:
            if self.current!=self.index.get():raise ValueError('선택한 프레임의 미리보기를 기다리세요.')
            d=self.reader.save(self.current);self.status.set(f'{self.current}번 좌우 쌍 저장 · 선택 {len(self.reader.selected)}쌍 · mono_left.csv / stereo_pairs.csv 생성')
        except Exception as exc:self.status.set(str(exc))

    def open_selected(self):
        os.startfile(self.reader.session.path if self.reader.session else self.reader.path)

    def close(self):
        if self.pending:self.win.after_cancel(self.pending)
        self.reader.close();self.win.destroy()
