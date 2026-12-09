"""StereoLab: local Windows stereo experiment workbench. Python + OpenCV + Tk."""
import argparse, concurrent.futures, json, os, sys, time, traceback, queue, threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import cv2
import numpy as np
from PIL import Image, ImageTk
from .core import PROPS, CameraWorker, Session, quality, find_board, board_signature, calibration_solve, rectification, write_json, wait_for_stable_board
from .video import StereoRecorder,FramePicker

HERE=Path(__file__).resolve().parent

class Lab:
    def __init__(self,root,args,parent=None):
        self.root=root;self.args=args;self.worker=None;self.session=None;self.cal=None;self.maps=None;self.cal_path=None
        self.stale=True;self.epoch=0;self.samples=[];self.board_config=None;self.board_size=None;self.jobs=[];self.last_seq=0
        self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=1);self.busy=False;self.last_small=None;self.motion=999
        self.board_cancel=threading.Event();self.board_progress=queue.Queue()
        self.recorder=None;self.record_reported=True;self.closing=False;self.last_video_path=None;self.record_limit_s=None
        self.rois=[(.2,.12,.8,.88),(.2,.12,.8,.88)];self.drag=None;self.burst_left=0;self.burst_meta=None;self.control_history=[]
        if parent is None:
            root.title('StereoLab 1.2 · 좌우 동영상 녹화')
            root.geometry(f'{min(1380,int(root.winfo_screenwidth()*.92))}x{min(900,int(root.winfo_screenheight()*.86))}')
            root.minsize(1020,700)
            root.configure(bg='#eaf0f5');root.protocol('WM_DELETE_WINDOW',self.close)
        style=ttk.Style();style.theme_use('clam');style.configure('.',font=('맑은 고딕',10))
        style.configure('TFrame',background='#eaf0f5');style.configure('TLabel',background='#eaf0f5',foreground='#173047')
        style.configure('TButton',padding=(9,6));style.configure('Accent.TButton',background='#176b85',foreground='white')
        style.configure('TNotebook.Tab',padding=(20,8));style.configure('TLabelframe',background='#eaf0f5')
        self.main=ttk.Frame(parent if parent is not None else root,padding=12);self.main.pack(fill='both',expand=True)
        if parent is None:
            head=ttk.Frame(self.main);head.pack(fill='x')
            ttk.Label(head,text='STEREO LAB',font=('맑은 고딕',21,'bold')).pack(side='left')
            ttk.Label(head,text='  빛·초점 → 보정 → 좌우 녹화 → 프레임 선택 · 각도 입력 없이 촬영',font=('맑은 고딕',11)).pack(side='left',padx=12)
        self.connection=tk.StringVar(value='연결 대기 · 프레임 저장은 촬영 버튼을 눌렀을 때만 합니다')
        ttk.Label(self.main,textvariable=self.connection).pack(anchor='w',pady=(5,7))
        bar=ttk.Frame(self.main);bar.pack(fill='x')
        self.left=tk.StringVar(value='1');self.right=tk.StringVar(value='2');self.res=tk.StringVar(value='1920x1080');self.backend=tk.StringVar(value='DSHOW')
        self.connection_fields=[]
        for title,var,values,width in [('왼쪽',self.left,[str(x) for x in range(8)],4),('오른쪽',self.right,[str(x) for x in range(8)],4),('요청 해상도',self.res,['1920x1080','1280x720','640x480'],12),('백엔드',self.backend,['DSHOW','MSMF'],8)]:
            ttk.Label(bar,text=title).pack(side='left',padx=(0,5));cb=ttk.Combobox(bar,textvariable=var,values=values,width=width,state='readonly');cb.pack(side='left',padx=(0,10));self.connection_fields.append(cb)
        ttk.Button(bar,text='연결',command=self.connect,style='Accent.TButton').pack(side='left')
        ttk.Button(bar,text='연결 해제',command=self.disconnect).pack(side='left',padx=5)
        ttk.Button(bar,text='좌우 바꾸기',command=self.swap).pack(side='left')
        self.clip=tk.BooleanVar(value=True);self.rect=tk.BooleanVar(value=False)
        ttk.Checkbutton(bar,text='포화 표시',variable=self.clip).pack(side='left',padx=8)
        ttk.Checkbutton(bar,text='보정 미리보기',variable=self.rect).pack(side='left')
        preview=ttk.Frame(self.main);preview.pack(fill='both',expand=True,pady=8)
        preview.columnconfigure(0,weight=1);preview.columnconfigure(1,weight=1);preview.rowconfigure(1,weight=1)
        self.canvases=[];self.metrics=[];self.images=[None,None];self.image_bounds=[None,None]
        for i,title in enumerate(['LEFT · 왼쪽','RIGHT · 오른쪽']):
            ttk.Label(preview,text=title,font=('맑은 고딕',11,'bold')).grid(row=0,column=i,sticky='w',padx=5)
            c=tk.Canvas(preview,bg='#132432',height=220,highlightthickness=0);c.grid(row=1,column=i,sticky='nsew',padx=4)
            c.create_text(220,120,text='연결 후 미리보기가 표시됩니다',fill='#a8bac9',font=('맑은 고딕',13))
            c.bind('<ButtonPress-1>',lambda e,n=i:self.roi_start(e,n));c.bind('<ButtonRelease-1>',lambda e,n=i:self.roi_end(e,n))
            self.canvases.append(c);v=tk.StringVar(value='ROI: 미리보기에서 머리 영역을 드래그하세요');self.metrics.append(v)
            ttk.Label(preview,textvariable=v,font=('맑은 고딕',9)).grid(row=2,column=i,sticky='w',padx=5,pady=4)
        self.health=tk.StringVar(value='빨강: RGB 중 하나 ≥250. 빛번짐 자체의 측정값은 아닙니다. ROI는 좌우 각각 선택합니다.')
        ttk.Label(self.main,textvariable=self.health).pack(anchor='w')
        nb=ttk.Notebook(self.main);nb.pack(fill='x',pady=7);self.tabs=nb
        tabs=[]
        for name in ['1  빛·초점','2  보정판','3  동영상 녹화','선택: 정지 촬영','사용 순서']:
            t=ttk.Frame(nb,padding=12);nb.add(t,text=name);tabs.append(t)
        self.light_tab(tabs[0]);self.cal_tab(tabs[1]);self.capture_tab(tabs[3]);self.video_tab(tabs[2]);self.help_tab(tabs[4]);nb.select(2)
        self.status=tk.StringVar(value='준비됨');ttk.Label(self.main,textvariable=self.status,font=('맑은 고딕',10,'bold')).pack(anchor='w')
        self.logbox=tk.Text(self.main,height=4,font=('Consolas',9),bg='#172c3c',fg='#d8e8f2',wrap='word',state='disabled')
        self.logbox.pack(fill='x',pady=(5,0))
        self.log('인덱스는 USB 재연결 시 달라질 수 있습니다. 한쪽 렌즈를 가려 좌우를 확인하세요.')
        root.after(100,self.tick)
        if args.auto_connect:root.after(400,self.connect)

    def log(self,text):
        self.logbox.configure(state='normal');self.logbox.insert('end',datetime.now().strftime('%H:%M:%S')+' '+str(text)+'\n');self.logbox.see('end');self.logbox.configure(state='disabled')
        self.status.set(str(text))

    def row_entry(self,parent,label,var,width=10):
        ttk.Label(parent,text=label).pack(side='left',padx=(0,5));ttk.Entry(parent,textvariable=var,width=width).pack(side='left',padx=(0,12))

    def light_tab(self,t):
        ttk.Label(t,text='MF920Pro 추정: 초점 링을 실제 머리 거리에서 조절한 뒤 고정하세요. 노출 값은 드라이버 원시 값입니다.').pack(anchor='w')
        row=ttk.Frame(t);row.pack(fill='x',pady=7)
        self.side=tk.StringVar(value='양쪽');ttk.Combobox(row,textvariable=self.side,values=['양쪽','왼쪽','오른쪽'],width=7,state='readonly').pack(side='left',padx=(0,10))
        self.prop=tk.StringVar(value='EXPOSURE');ttk.Combobox(row,textvariable=self.prop,values=list(PROPS),width=18,state='readonly').pack(side='left',padx=(0,8))
        self.prop_value=tk.StringVar(value='-7');self.row_entry(row,'값',self.prop_value,7)
        ttk.Button(row,text='값 적용',command=self.apply_control).pack(side='left')
        ttk.Button(row,text='노출 −7',command=lambda:self.exposure(-7)).pack(side='left',padx=5)
        ttk.Button(row,text='노출 −8',command=lambda:self.exposure(-8)).pack(side='left')
        ttk.Button(row,text='노출 −9',command=lambda:self.exposure(-9)).pack(side='left',padx=5)
        self.readback=tk.StringVar(value='읽기값: 연결 후 표시 · -1/0 반환만으로 지원 여부를 확정하지 않습니다.')
        ttk.Label(t,textvariable=self.readback).pack(anchor='w',pady=4)
        ttk.Label(t,text='현재 조명 실사 비교: −7에서 가로 띠 감소, −8에서 강한 띠 확인. 적용 후 원본 영상의 줄무늬·포화를 함께 확인하세요.').pack(anchor='w')
        ttk.Label(t,text='순서: 렌즈 확인 → 직접 조명은 화면 밖으로 → 가로 줄무늬와 머리 영역 포화 함께 확인 → 좌우 밝기 일치 → 초점 고정.').pack(anchor='w',pady=4)
        ttk.Label(t,text='AUTO_EXPOSURE 값 체계는 백엔드마다 다릅니다. 빠른 노출 버튼은 DSHOW에서 수동(0)을 먼저 요청합니다.').pack(anchor='w')

    def cal_tab(self,t):
        row=ttk.Frame(t);row.pack(fill='x')
        self.cols=tk.StringVar(value='9');self.rows=tk.StringVar(value='6');self.square=tk.StringVar(value='20');self.baseline=tk.StringVar(value='100')
        for label,var in [('내부 가로 코너',self.cols),('세로 코너',self.rows),('실측 한 칸 mm',self.square)]:self.row_entry(row,label,var,5)
        self.row_entry(row,'렌즈 중심 간 mm',self.baseline,5)
        ttk.Button(row,text='보정판 PDF 열기',command=self.open_board).pack(side='left')
        row=ttk.Frame(t);row.pack(fill='x',pady=8)
        ttk.Button(row,text='정지 확인 후 보정판 저장',command=self.capture_board,style='Accent.TButton').pack(side='left')
        ttk.Button(row,text='촬영 취소',command=self.board_cancel.set).pack(side='left',padx=4)
        ttk.Button(row,text='새 보정 계산',command=self.solve).pack(side='left',padx=5)
        ttk.Button(row,text='보정 NPZ 불러오기',command=self.load_cal).pack(side='left')
        ttk.Button(row,text='이전 보정판 촬영 불러오기',command=self.load_samples).pack(side='left',padx=5)
        ttk.Button(row,text='실물/장치 변경 표시',command=self.invalidate).pack(side='left')
        self.cal_status=tk.StringVar(value='보정판 0쌍 · 원본은 항상 보존 · 초점/지그/해상도/좌우 순서가 바뀌면 다시 보정')
        ttk.Label(t,textvariable=self.cal_status,wraplength=1200).pack(anchor='w')
        ttk.Label(t,text='2초 준비 → 양쪽 코너 이동 ≤2px가 1.2초 유지될 때 저장. 흔들리면 기다리고, 25초 후 취소. 판을 받침에 고정하세요.').pack(anchor='w',pady=5)
        ttk.Label(t,text='매 5번째 쌍은 계산에서 제외해 검증합니다. 목표(참고): 검증 수직오차 중앙값 ≤1 px, P95 ≤2 px. 치수 정확도 인증은 아닙니다.').pack(anchor='w')

    def capture_tab(self,t):
        default=HERE/'sessions';self.output=tk.StringVar(value=str(default));self.subject=tk.StringVar(value='rig_test_01');self.condition=tk.StringVar(value='diffuse_manual')
        row=ttk.Frame(t);row.pack(fill='x');self.row_entry(row,'저장 위치',self.output,82);ttk.Button(row,text='폴더 선택',command=self.choose_output).pack(side='left')
        row=ttk.Frame(t);row.pack(fill='x',pady=6);self.row_entry(row,'대상',self.subject,16);self.row_entry(row,'조건 이름',self.condition,20)
        self.angle=tk.StringVar(value='');self.step=tk.StringVar(value='15');self.ring=tk.StringVar(value='eye');self.count=tk.StringVar(value='3')
        self.row_entry(row,'각도(선택)°',self.angle,5);self.row_entry(row,'다음 간격°',self.step,4)
        ttk.Combobox(row,textvariable=self.ring,values=['low','eye','high'],width=6,state='readonly').pack(side='left',padx=8);self.row_entry(row,'연속 쌍 수',self.count,3)
        row=ttk.Frame(t);row.pack(fill='x',pady=4)
        ttk.Button(row,text='새 세션',command=self.new_session).pack(side='left')
        ttk.Button(row,text='정지 후 촬영',command=self.capture_experiment,style='Accent.TButton').pack(side='left',padx=6)
        ttk.Button(row,text='촬영 중단',command=self.cancel_burst).pack(side='left')
        ttk.Button(row,text='다음 각도',command=self.next_angle).pack(side='left',padx=6)
        ttk.Button(row,text='단안 / 스테레오 목록 내보내기',command=self.export).pack(side='left')
        ttk.Button(row,text='저장 폴더 열기',command=self.open_session).pack(side='left',padx=6)
        self.save_status=tk.StringVar(value='저장 0쌍 · 지그는 직접 돌리고 멈추세요. 프로그램은 모터를 제어하지 않습니다.')
        ttk.Label(t,textvariable=self.save_status).pack(anchor='w',pady=4)
        ttk.Label(t,text='움직임 지표가 안정된 뒤 2초 대기하여 원본 PNG를 저장합니다. 수신 시각은 PC 기준이며 하드웨어 동기화가 아닙니다.').pack(anchor='w')

    def recording_active(self):
        return self.recorder is not None and not self.recorder.done.is_set()

    def video_tab(self,t):
        row=ttk.Frame(t);row.pack(fill='x')
        self.row_entry(row,'저장 위치',self.output,76);ttk.Button(row,text='폴더 선택',command=self.choose_output).pack(side='left')
        row=ttk.Frame(t);row.pack(fill='x',pady=5)
        self.row_entry(row,'대상',self.subject,15);self.row_entry(row,'조건 이름',self.condition,18)
        ttk.Label(row,text='높이').pack(side='left');ttk.Combobox(row,textvariable=self.ring,values=['low','eye','high'],width=6,state='readonly').pack(side='left',padx=7)
        ttk.Button(row,text='최근 통과 보정',command=self.load_recent_cal).pack(side='left',padx=4)
        ttk.Button(row,text='보정 파일 선택',command=self.load_cal).pack(side='left')
        row=ttk.Frame(t);row.pack(fill='x',pady=4)
        ttk.Button(row,text='● 좌우 녹화 시작',command=self.start_video,style='Accent.TButton').pack(side='left')
        ttk.Button(row,text='■ 녹화 종료',command=self.stop_video).pack(side='left',padx=5)
        ttk.Button(row,text='10초 시험 녹화',command=lambda:self.start_video(10)).pack(side='left')
        ttk.Button(row,text='녹화 폴더',command=self.open_video_folder).pack(side='left',padx=5)
        ttk.Button(row,text='영상에서 프레임 고르기',command=self.pick_frames).pack(side='left')
        self.video_status=tk.StringVar(value='녹화 대기 · 각도 미측정 · ROI와 무관하게 좌우 전체 원본 저장')
        self.video_cal_status=tk.StringVar(value='보정 파일: 최근 통과 보정 또는 보정 파일 선택을 눌러 포함하세요.')
        ttk.Label(t,textvariable=self.video_status,wraplength=1200).pack(anchor='w',pady=3)
        ttk.Label(t,textvariable=self.video_cal_status,wraplength=1200).pack(anchor='w')
        ttk.Label(t,text='시험 속도: 한 바퀴 2~3분(90°에 30~45초). 머리는 고정, 지그만 부드럽게. 영상의 흐림·좌우 차이를 먼저 확인하세요.').pack(anchor='w',pady=3)
        ttk.Label(t,text='무손실 AVI 2개 + 실제 수신 시각 저장. 센서 동기화는 미검증. 녹화 중 노출·초점·지그 간격을 바꾸지 마세요.').pack(anchor='w')

    def load_recent_cal(self):
        if self.recording_active():self.log('녹화를 종료한 뒤 보정을 변경하세요.');return
        try:
            candidates=[]
            for folder in {HERE/'sessions',Path(self.output.get())}:
                for f in folder.glob('session_*/calibration_*.json'):
                    try:
                        d=json.loads(f.read_text(encoding='utf-8'))
                        if d.get('screening_target_met') and f.with_suffix('.npz').exists():candidates.append(f.with_suffix('.npz'))
                    except (OSError,ValueError):continue
            fallback=HERE/'known_good_calibration.npz'
            if not candidates and fallback.exists():candidates=[fallback]
            if not candidates:raise ValueError('통과한 보정 파일을 찾지 못했습니다. 보정 파일 선택으로 지정하세요.')
            self.load_cal(max(candidates,key=lambda f:f.stat().st_mtime))
        except Exception as e:self.log(e)

    def start_video(self,limit_s=None):
        try:
            if self.recording_active() or self.busy or self.burst_left:raise ValueError('진행 중인 촬영/저장/계산을 먼저 종료하세요.')
            p=self.current()
            if p['seq']<5 or p['fps']<1:raise ValueError('카메라 수신 속도가 안정될 때까지 잠시 기다리세요.')
            size=(p['frames'][0].shape[1],p['frames'][0].shape[0])
            # No angle field is read here, including when an invalid manual value remains in the still tab.
            meta={'kind':'continuous_video','subject':self.subject.get(),'condition':self.condition.get(),'height_ring':self.ring.get(),
                'device_indices':p['device_indices'],'backend':p['backend'],'demo':p['demo'],'properties_at_start':p['properties'],
                'calibration_source':str(self.cal_path) if self.cal_path else None,'calibration_needs_recheck':self.stale,
                'roi_used_for_recording':False,'test_duration_s':limit_s,'opencv':cv2.__version__}
            r=StereoRecorder(self.output.get(),size,round(min(120.,max(1.,p['fps'])),3),meta,self.cal)
            self.recorder=r;self.record_reported=False;self.record_limit_s=limit_s;self.last_video_path=r.path
            r.start();self.worker.set_recorder(r)
            self.log(('10초 시험 녹화' if limit_s else '좌우 동영상 녹화')+' 시작 · 각도 미측정 · 전체 원본 저장')
            if self.cal is None or self.stale:self.video_cal_status.set('주의: 유효한 현재 보정이 지정되지 않았습니다. 영상은 저장되며 복원 전에 보정을 확인해야 합니다.')
        except Exception as e:self.log(e)

    def stop_video(self,reason='user_stop'):
        if self.recording_active():
            if self.worker:self.worker.set_recorder(None)
            self.recorder.stop(reason);self.record_limit_s=None
            self.video_status.set('받은 프레임 저장 후 좌우 영상 파일 검증 중…')

    def open_video_folder(self):
        path=self.last_video_path or Path(self.output.get());path.mkdir(parents=True,exist_ok=True);os.startfile(path)

    def pick_frames(self):
        if self.recording_active():self.log('녹화를 종료하고 파일 저장이 끝난 뒤 프레임을 선택하세요.');return
        path=filedialog.askdirectory(title='recording.json과 left/right.avi가 있는 video 폴더',initialdir=str(self.last_video_path or self.output.get()))
        if path:
            try:FramePicker(self.root,path)
            except Exception as e:self.log(e)

    def help_tab(self,t):
        lines=['① 연결 → 한쪽 렌즈를 가려 LEFT/RIGHT 확인. 필요하면 연결 해제 후 좌우 바꾸기.',
          '② 원본 미리보기에서 각 머리 ROI 드래그. 조명·노출·수동 초점 조정. 초점 링과 지그를 고정.',
          '③ PDF를 실제 크기 100%로 인쇄하고 100 mm 눈금을 자로 확인. 평평한 판에 붙여 25~40쌍 촬영.',
          '④ 새 보정 계산 → 검증 오차 확인 → 별도 보정판 자세에서 다시 검사. 수평선은 육안 보조선입니다.',
          '⑤ 동영상 탭 → 최근 통과 보정 → 10초 시험 녹화 → 확인 후 좌우 녹화 시작. 각도와 ROI 지정은 필요 없습니다.',
          '⑥ 한 바퀴 2~3분으로 천천히 회전 → 녹화 종료 → 프레임 고르기. 복원은 이후 별도 처리합니다.']
        for line in lines:ttk.Label(t,text=line).pack(anchor='w',pady=2)

    def invalidate(self):
        if self.recording_active():self.log('녹화를 종료한 뒤 설정을 변경하세요.');return
        self.board_cancel.set()
        self.stale=True;self.epoch+=1;self.maps=None;self.rect.set(False)
        self.samples=[];self.board_config=None;self.board_size=None
        self.cal_status.set('현재 설정 재확인 필요 · 보정판 목록 초기화 (디스크 원본은 보존)')
        self.log('보정 재확인 필요: 초점·줌·지그·카메라 순서/설정 변경. 새 보정 또는 검증 후 불러오세요.')

    def connect(self):
        if self.recording_active():self.log('녹화를 종료한 뒤 재연결하세요.');return
        if self.busy:self.log('저장/계산 완료 후 연결하세요.');return
        if self.worker and self.worker.is_alive():self.log('연결 중입니다. 먼저 연결 해제하세요.');return
        try:
            a,b=int(self.left.get()),int(self.right.get());size=tuple(map(int,self.res.get().split('x')))
            if a==b:raise ValueError('서로 다른 카메라 인덱스를 선택하세요.')
            self.invalidate();self.last_seq=0;self.last_small=None;self.motion=999
            self.worker=CameraWorker(a,b,size,self.backend.get(),self.args.demo);self.worker.start();self.connection.set('카메라 연결 중…')
            for cb in self.connection_fields:cb.configure(state='disabled')
        except Exception as e:self.log(e)

    def disconnect(self):
        self.stop_video('camera_disconnected')
        self.cancel_burst()
        if self.worker:self.worker.stop_event.set()
        self.connection.set('연결 종료 요청 · 카메라가 해제되면 재연결할 수 있습니다.');self.invalidate()

    def swap(self):
        if self.worker and self.worker.is_alive():self.log('좌우 변경 전 연결을 해제하세요.');return
        a=self.left.get();self.left.set(self.right.get());self.right.set(a);self.invalidate()

    def current(self):
        p=self.worker.snapshot() if self.worker else None
        if not p or not self.worker.is_alive() or self.worker.stop_event.is_set():raise ValueError('카메라를 먼저 연결하세요.')
        if time.perf_counter()-p['received_monotonic']>2:raise ValueError('최신 영상 수신이 2초 이상 지연되었습니다. 촬영하지 않습니다.')
        return p

    def selected_sides(self):return [0,1] if self.side.get()=='양쪽' else [0 if self.side.get()=='왼쪽' else 1]

    def apply_control(self):
        try:
            if self.recording_active():raise ValueError('녹화를 종료한 뒤 제어값을 변경하세요.')
            if self.busy or self.burst_left:raise ValueError('촬영/계산 완료 후 제어값을 변경하세요.')
            self.current();name=self.prop.get();v=float(self.prop_value.get())
            if not np.isfinite(v):raise ValueError('유한한 숫자 필요')
            if self.args.demo:raise ValueError('DEMO에서는 카메라를 제어하지 않습니다.')
            for n in self.selected_sides():self.worker.commands.put((n,name,v))
            if name in ('FOCUS','AUTOFOCUS','ZOOM'):self.invalidate()
        except Exception as e:self.log(e)

    def exposure(self,value):
        try:
            if self.recording_active():raise ValueError('녹화를 종료한 뒤 노출을 변경하세요.')
            if self.busy or self.burst_left:raise ValueError('촬영/계산 완료 후 노출을 변경하세요.')
            self.current()
            if self.args.demo:raise ValueError('DEMO에서는 카메라를 제어하지 않습니다.')
            for n in self.selected_sides():
                if self.backend.get()=='DSHOW':self.worker.commands.put((n,'AUTO_EXPOSURE',0))
                self.worker.commands.put((n,'EXPOSURE',value))
            self.prop.set('EXPOSURE');self.prop_value.set(str(value))
        except Exception as e:self.log(e)

    def submit(self,fn,callback):
        if self.busy:self.log('저장/계산 작업 완료 후 다시 눌러 주세요.');return False
        self.busy=True;f=self.pool.submit(fn);self.jobs.append((f,callback));return True

    def choose_output(self):
        path=filedialog.askdirectory()
        if path:self.output.set(path)

    def new_session(self):
        if self.recording_active():self.log('녹화를 종료한 뒤 새 세션을 만드세요.');return
        if self.busy or self.burst_left:self.log('촬영/계산이 끝난 뒤 새 세션을 만드세요.');return
        try:
            self.session=Session(self.output.get(),{'model':'Spedal MF920Pro (user estimate)','opencv':cv2.__version__,
                'subject':self.subject.get(),'demo':bool(self.args.demo)})
            self.samples=[];self.board_config=None;self.board_size=None;self.log('새 세션: '+str(self.session.path))
            self.save_status.set('저장 0쌍 · '+str(self.session.path));self.cal_status.set('새 세션 · 보정판 0쌍')
        except Exception as e:self.log(e)

    def ensure_session(self):
        if self.session is None:self.new_session()
        if self.session is None:raise ValueError('세션 생성 실패')

    def metadata(self,kind):
        angle=float(self.angle.get()) if self.angle.get().strip() else None
        if angle is not None and not np.isfinite(angle):raise ValueError('각도는 유한한 숫자여야 합니다.')
        return dict(kind=kind,angle_deg_manual=angle,height_ring=self.ring.get(),condition=self.condition.get(),subject=self.subject.get(),
                    roi_normalized=self.rois,calibration_path=str(self.cal_path) if self.cal_path else None,
                    calibration_needs_recheck=self.stale,control_history=list(self.control_history))

    def capture_board(self):
        try:
            if self.recording_active():raise ValueError('녹화를 종료한 뒤 보정판을 촬영하세요.')
            if self.busy or self.burst_left:raise ValueError('진행 중인 작업을 기다리세요.')
            p=self.current();cfg=(int(self.cols.get()),int(self.rows.get()),float(self.square.get()))
            __import__('core').board_object(*cfg)
            size=(p['frames'][0].shape[1],p['frames'][0].shape[0])
            if self.board_config and (cfg!=self.board_config or size!=self.board_size):raise ValueError('보정판/해상도가 바뀌었습니다. 새 세션을 만드세요.')
            self.ensure_session();meta=self.metadata('calibration');meta['board']={'cols':cfg[0],'rows':cfg[1],'square_mm':cfg[2]}
            session=self.session;prev=list(self.samples);cal=self.cal;stale=self.stale;epoch=self.epoch;worker=self.worker
            self.board_cancel.clear()
            def work():
                captured,corners,stability=wait_for_stable_board(worker,cfg[0],cfg[1],self.board_cancel,self.board_progress.put)
                meta['board_stability']=stability
                # Avoid ambiguous 180° chessboard ordering; reject instead of silently flip.
                v0=corners[0][-1,0]-corners[0][0,0];v1=corners[1][-1,0]-corners[1][0,0]
                if np.dot(v0,v1)<=0:raise ValueError('좌우 코너 순서가 반대입니다. 판을 덜 기울여 다시 촬영하세요.')
                if prev:
                    dist=min(np.sqrt(np.mean((corners[0]-s['left'])**2)) for s in prev)
                    if dist<12:raise ValueError('기존 자세와 너무 비슷합니다. 보정판의 위치·거리·기울기를 바꿔 주세요.')
                sig=board_signature(corners[0],size);meta['corners']=[x.tolist() for x in corners];meta['coverage_left']=sig
                if cal is not None and not stale:
                    _,(r1,r2,p1,p2,_)=rectification(cal,size)
                    a=cv2.undistortPoints(corners[0],cal['K1'],cal['D1'],R=r1,P=p1);b=cv2.undistortPoints(corners[1],cal['K2'],cal['D2'],R=r2,P=p2)
                    dy=np.abs(a.reshape(-1,2)[:,1]-b.reshape(-1,2)[:,1]);meta['loaded_cal_validation']={'median_px':float(np.median(dy)),'p95_px':float(np.percentile(dy,95))}
                if self.board_cancel.is_set():raise ValueError('보정판 촬영 취소')
                data=session.save(captured,meta);return corners,data,sig
            def done(result):
                if epoch!=self.epoch:self.log('설정이 바뀌어 이전 보정판 촬영을 현재 계산 목록에 넣지 않았습니다. 원본은 보존했습니다.');return
                corners,data,sig=result;self.board_config=cfg;self.board_size=size
                self.samples.append({'left':corners[0],'right':corners[1],'id':data['id']})
                msg=f'보정판 {len(self.samples)}쌍 저장 · 화면 면적 {sig[2]*100:.1f}% · 중심 ({sig[0]:.2f}, {sig[1]:.2f})'
                if 'loaded_cal_validation' in data:msg+=' · 현재 보정 검증 '+str(data['loaded_cal_validation'])
                self.cal_status.set(msg);self.saved(data);self.log(msg)
            self.submit(work,done);self.log('2초 준비 후 보정판 정지 검사 중… 원본 크기의 코너 움직임으로 확인합니다.')
        except Exception as e:self.log(e)

    def solve(self):
        try:
            if self.recording_active():raise ValueError('녹화를 종료한 뒤 보정을 계산하세요.')
            if self.busy or self.burst_left:raise ValueError('진행 중인 작업을 기다리세요.')
            if len(self.samples)<15:raise ValueError('최소 15쌍, 권장 25~40쌍의 다양한 보정판 자세가 필요합니다.')
            samples=list(self.samples);cfg=self.board_config;size=self.board_size;session=self.session;epoch=self.epoch
            baseline=float(self.baseline.get())
            if not np.isfinite(baseline) or baseline<=0:raise ValueError('렌즈 중심 간 거리는 양의 mm 숫자여야 합니다.')
            def work():
                cal,report=calibration_solve(samples,size,*cfg);stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');path=session.path/('calibration_'+stamp+'.npz')
                report['user_baseline_reference_mm']=baseline;report['baseline_difference_mm']=report['baseline_mm']-baseline
                report['baseline_check_tolerance_mm']=max(5.,baseline*.05)
                report['baseline_reference_check_met']=abs(report['baseline_difference_mm'])<=report['baseline_check_tolerance_mm']
                report['screening_target_met']=report['screening_target_met'] and report['baseline_reference_check_met']
                np.savez(path,**cal);write_json(path.with_suffix('.json'),report);return cal,report,path
            def done(result):
                candidate,report,path=result
                if report['screening_target_met'] and self.epoch==epoch:
                    self.cal=candidate;self.cal_path=path;self.maps=None;self.stale=False
                    self.video_cal_status.set('녹화에 보정 사본 포함: '+path.name+' · 초점/지그 유지 전제')
                else:
                    self.stale=True;self.rect.set(False)
                text=f'검증 {report["heldout_pairs"]}쌍 · 수직 중앙값 {report["heldout_vertical_median_px"]:.2f}px / P95 {report["heldout_vertical_p95_px"]:.2f}px · 기선 {report["baseline_mm"]:.2f}mm'
                text+=f' (실측 대비 {report["baseline_difference_mm"]:+.2f}mm)'
                text+=f' · 훈련 제외 {len(report.get("excluded_training_pairs",[]))}쌍'
                text+=' · 참고 목표 통과' if report['screening_target_met'] else ' · 검증 실패: 파일만 저장, 자동 적용 안 함'
                self.cal_status.set(text);self.log(text)
                self.log('보정 결과 파일: '+str(path))
            self.submit(work,done);self.log('새 보정 계산 중… 홀드아웃 영상은 계산에 사용하지 않습니다.')
        except Exception as e:self.log(e)

    def load_samples(self):
        if self.recording_active():self.log('녹화를 종료한 뒤 보정판 촬영을 불러오세요.');return
        if self.busy or self.burst_left:return
        path=filedialog.askdirectory(title='보정판을 촬영한 session 폴더 선택')
        if not path:return
        try:
            samples=[];configs=set();sizes=set()
            for f in sorted(Path(path).glob('[0-9]*/pair.json')):
                d=json.loads(f.read_text(encoding='utf-8'))
                if d.get('kind')!='calibration':continue
                b=d['board'];configs.add((b['cols'],b['rows'],b['square_mm']));sizes.add(tuple(d['image_size']))
                samples.append({'id':str(f.parent),'left':np.array(d['corners'][0],np.float32),'right':np.array(d['corners'][1],np.float32)})
            if not samples or len(configs)!=1 or len(sizes)!=1:raise ValueError('유효한 단일 설정 보정판 촬영 묶음이 아닙니다.')
            self.ensure_session();self.samples=samples;self.board_config=configs.pop();self.board_size=sizes.pop()
            for var,val in zip((self.cols,self.rows,self.square),self.board_config):var.set(str(val))
            self.cal_status.set(f'이전 보정판 {len(samples)}쌍 불러옴 · 원본 유지');self.log(self.cal_status.get())
        except Exception as e:self.log(e)

    def load_cal(self,path=None):
        if self.recording_active():self.log('녹화를 종료한 뒤 보정을 변경하세요.');return
        path=path or filedialog.askopenfilename(filetypes=[('OpenCV calibration','*.npz')])
        if not path:return
        try:
            with np.load(path,allow_pickle=False) as z:d={k:z[k] for k in z.files}
            p=self.current();size=(p['frames'][0].shape[1],p['frames'][0].shape[0])
            if 'image_size' not in d:
                value=simpledialog.askstring('보정 원본 크기 확인','파일에 영상 크기가 없습니다. 보정 당시 원본 가로x세로를 입력하세요.\n모르면 취소하세요. 현재 미리보기 크기를 추측해 넣으면 안 됩니다.')
                if not value:return
                d['image_size']=np.array(tuple(map(int,value.lower().split('x'))))
            self.maps,_=rectification(d,size);self.cal=d;self.cal_path=Path(path);self.stale=False
            if hasattr(self,'video_cal_status'):self.video_cal_status.set('녹화에 보정 사본 포함: '+Path(path).name+' · 초점/지그 유지 전제')
            self.cal_status.set(f'불러옴: {Path(path).name} · 기선 원시 단위 {np.linalg.norm(d["T"]):.3f} · 판 검증 전, 단위는 원본 메타데이터 확인')
            self.log('보정 불러옴. 현재 초점·좌우 순서·지그와 일치하는지 새 보정판 자세로 검증하세요.')
        except Exception as e:self.log(e)

    def capture_experiment(self):
        try:
            if self.recording_active():raise ValueError('녹화를 종료한 뒤 정지 촬영하세요.')
            if self.busy or self.burst_left:raise ValueError('진행 중인 촬영/계산이 있습니다.')
            self.current();n=int(self.count.get())
            if not 1<=n<=20:raise ValueError('연속 촬영은 1~20쌍입니다.')
            self.ensure_session();self.burst_meta=self.metadata('experiment');self.burst_left=n
            self.burst_start=time.perf_counter();self.burst_deadline=self.burst_start+20;self.still_since=None;self.next_shot=self.burst_start+2
            self.log('촬영 대기: 지그와 대상을 멈추세요. 움직임이 안정되면 저장합니다.')
        except Exception as e:self.log(e)

    def cancel_burst(self):
        if self.burst_left:self.log('연속 촬영 중단. 이미 저장 중인 1쌍은 완료됩니다.')
        self.burst_left=0

    def saved(self,data):
        self.save_status.set(f'저장 {self.session.count}쌍 · 최근 {data["id"]} · '+str(self.session.path))
        if data.get('index_warning'):self.log('원본 쌍은 저장됨. 목록 기록 실패: '+data['index_warning'])
        if data.get('duplicate_pixels'):self.log('경고: 이전 저장과 픽셀이 완전히 같은 쌍입니다. 장치 프레임 반복을 확인하세요.')

    def next_angle(self):
        try:
            if self.burst_left or self.busy:raise ValueError('촬영 완료 후 각도를 변경하세요.')
            self.angle.set(f'{(float(self.angle.get() or 0)+float(self.step.get()))%360:g}')
        except Exception as e:self.log(e)

    def export(self):
        if not self.session:self.log('세션을 먼저 만드세요.');return
        if self.busy or self.burst_left:self.log('저장이 끝난 뒤 내보내세요.');return
        try:self.log(f'동일 {self.session.export()}쌍으로 mono_left.csv / stereo_pairs.csv 생성')
        except Exception as e:self.log(e)

    def open_session(self):
        path=self.session.path if self.session else Path(self.output.get())
        path.mkdir(parents=True,exist_ok=True);os.startfile(path)

    def open_board(self):
        paths=list(HERE.glob('*보정판*.pdf'))
        if paths:os.startfile(paths[0])
        else:self.log('앱 폴더에 보정판 PDF가 없습니다.')

    def roi_start(self,e,n):
        if self.rect.get():self.log('ROI 선택은 보정 미리보기를 끈 원본 화면에서 하세요.');return
        self.drag=(n,e.x,e.y)

    def roi_end(self,e,n):
        if not self.drag or self.drag[0]!=n or not self.image_bounds[n]:return
        _,sx,sy=self.drag;ox,oy,w,h=self.image_bounds[n];self.drag=None
        x1,x2=sorted([max(0,min(1,(x-ox)/w)) for x in (sx,e.x)]);y1,y2=sorted([max(0,min(1,(y-oy)/h)) for y in (sy,e.y)])
        if x2-x1>.03 and y2-y1>.03:self.rois[n]=(x1,y1,x2,y2);self.log(('왼쪽' if n==0 else '오른쪽')+' ROI 설정')

    def draw(self,p):
        size=(p['frames'][0].shape[1],p['frames'][0].shape[0]);frames=p['frames']
        if self.rect.get():
            if self.cal is None or self.stale:self.rect.set(False);self.log('현재 설정의 보정 파일을 먼저 계산/불러오기 하세요.')
            else:
                try:
                    if self.maps is None:self.maps,_=rectification(self.cal,size)
                    frames=[cv2.remap(f,*m,cv2.INTER_LINEAR) for f,m in zip(frames,self.maps)]
                except Exception as e:self.rect.set(False);self.log(e)
        qs=[quality(f,r) for f,r in zip(p['frames'],self.rois)]
        small=[cv2.cvtColor(cv2.resize(f,(160,90)),cv2.COLOR_BGR2GRAY) for f in p['frames']]
        if self.last_small is not None:self.motion=max(float(np.mean(np.abs(a.astype(float)-b.astype(float)))) for a,b in zip(small,self.last_small))
        self.last_small=small
        for i,(f,c,q) in enumerate(zip(frames,self.canvases,qs)):
            cw,ch=max(10,c.winfo_width()),max(10,c.winfo_height());scale=min(cw/size[0],ch/size[1]);w,h=int(size[0]*scale),int(size[1]*scale)
            display=cv2.resize(f,(w,h))
            if self.clip.get():display[display.max(2)>=250]=(40,40,245)
            if not self.rect.get():
                x1,y1,x2,y2=self.rois[i];cv2.rectangle(display,(int(x1*w),int(y1*h)),(int(x2*w),int(y2*h)),(60,230,210),1)
            else:
                for y in range(20,h,35):cv2.line(display,(0,y),(w,y),(0,220,210),1)
            self.images[i]=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(display,cv2.COLOR_BGR2RGB)))
            ox,oy=(cw-w)//2,(ch-h)//2;c.delete('all');c.create_image(ox,oy,anchor='nw',image=self.images[i]);self.image_bounds[i]=(ox,oy,w,h)
            self.metrics[i].set(f'ROI 밝기 {q["mean"]:.0f}/255  |  포화 {q["clip_any_pct"]:.1f}%  |  백색 {q["clip_white_pct"]:.1f}%  |  초점 보조(축소) {q["sharpness"]:.0f}')
        self.connection.set(f'{"DEMO · " if p["demo"] else "LIVE · "}실제 {size[0]}×{size[1]} · 수신 {p["fps"]:.1f} 쌍/s · #{p["seq"]} · 센서 동기화 미검증')
        self.health.set(f'좌우 ROI 밝기 차이 {abs(qs[0]["mean"]-qs[1]["mean"]):.1f}  |  움직임 지표 {self.motion:.2f} (임시 기준 <3)  |  선명도는 같은 대상·ROI에서만 비교')
        self.readback.set('읽기값: '+'  /  '.join(f'{"L" if i==0 else "R"} 노출 {x.get("EXPOSURE")} · 자동노출 {x.get("AUTO_EXPOSURE")} · 게인 {x.get("GAIN")} · WB {x.get("WB_TEMPERATURE")}' for i,x in enumerate(p['properties'])))
        return qs

    def tick(self):
        try:
            if self.recorder:
                r=self.recorder
                if not r.done.is_set():
                    elapsed=time.perf_counter()-r.started
                    self.video_status.set(f'{r.phase} · {elapsed:.1f}초 · 저장 {r.written}쌍 · 대기 {r.queue.qsize()} · 누락 {r.dropped}쌍')
                    if self.record_limit_s and elapsed>=self.record_limit_s:self.stop_video('test_10s_complete')
                    if not self.worker or not self.worker.is_alive():self.stop_video('camera_stopped')
                elif not self.record_reported:
                    self.record_reported=True
                    if self.worker:self.worker.set_recorder(None)
                    self.video_status.set(('오류: '+r.error) if r.error else f'저장 완료 · {r.written}쌍 · 누락 {r.dropped}쌍 · '+str(r.path))
                    self.log(self.video_status.get())
                    if self.closing:self.finish_close();return
            while not self.board_progress.empty():self.status.set(self.board_progress.get_nowait())
            for job,callback in list(self.jobs):
                if job.done():
                    self.jobs.remove((job,callback));self.busy=False
                    try:callback(job.result())
                    except Exception as e:self.burst_left=0;self.log('실패: '+str(e))
            if self.worker:
                while not self.worker.events.empty():
                    kind,data=self.worker.events.get_nowait()
                    if kind=='control':
                        self.control_history.append(data);self.log(f'{"L" if data["side"]==0 else "R"} {data["property"]}={data["requested"]} 요청 → set={data["accepted"]}, 읽기값={data["readback"]}')
                    elif kind=='error':self.connection.set(data);self.log(data);self.burst_left=0
                    elif kind=='stopped':
                        self.connection.set('카메라 연결 종료');self.log('카메라 해제 완료')
                        for cb in self.connection_fields:cb.configure(state='readonly')
                    elif kind=='connected':
                        self.log('카메라 연결 완료 · 노출/초점 값은 자동 변경하지 않았습니다.')
                p=self.worker.snapshot()
                if p and p['seq']!=self.last_seq:
                    self.last_seq=p['seq'];qs=self.draw(p)
                    if self.burst_left and not self.busy:
                        now=time.perf_counter()
                        if self.motion<3:
                            if self.still_since is None:self.still_since=now
                        else:self.still_since=None
                        if now>self.burst_deadline:self.cancel_burst();self.log('20초 동안 안정 조건을 못 찾았습니다. 지그·대상·빛을 고정하고 재시도하세요.')
                        elif self.still_since and now-self.still_since>=1 and now>=self.next_shot:
                            meta=dict(self.burst_meta,quality=qs,motion_proxy=self.motion,quality_thresholds_are_heuristic=True)
                            session=self.session
                            def done(d):
                                self.saved(d);self.burst_left=max(0,self.burst_left-1);self.next_shot=time.perf_counter()+.5
                                if self.burst_left==0:self.log('촬영 완료 · 지그를 다음 수기 각도로 이동하세요.')
                            self.submit(lambda p=p,meta=meta:session.save(p,meta),done)
                if p and self.worker.is_alive() and time.perf_counter()-p['received_monotonic']>2:self.connection.set('프레임 수신 지연 >2초 · 저장 금지')
        except Exception as e:self.log('화면 갱신 오류: '+str(e))
        self.root.after(100,self.tick)

    def close(self):
        if self.recording_active():
            self.closing=True;self.stop_video('window_closed');self.log('녹화 파일을 마무리한 뒤 창을 닫습니다.');return
        self.finish_close()

    def finish_close(self):
        self.burst_left=0
        self.board_cancel.set()
        if self.worker:self.worker.stop_event.set()
        self.pool.shutdown(wait=False,cancel_futures=True);self.root.destroy()

def main():
    p=argparse.ArgumentParser();p.add_argument('--auto-connect',action='store_true');p.add_argument('--demo',nargs=2);p.add_argument('--smoke-seconds',type=int,default=0)
    args=p.parse_args();root=tk.Tk();app=Lab(root,args)
    if args.smoke_seconds:root.after(args.smoke_seconds*1000,app.close)
    root.mainloop()

if __name__=='__main__':main()
