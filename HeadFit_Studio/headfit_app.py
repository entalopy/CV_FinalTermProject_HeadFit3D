"""HeadFit Studio: capture, reconstruct, edit, register AR and export."""

import argparse
import base64
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageTk
import trimesh

from headfit_data import HERE, auto_region, cv_read, load_config, new_directory, read_json, write_json
from headfit_reference import reference_manifest
from headfit_stereo import rectification, rectified

CONFIG_PATH = HERE / "headfit_config.json"
MODES = {"웹캠 두 대": "webcam", "RealSense D455": "depth"}
WEB_METHODS = {
    "multiview":"다중 프레임 특징점", "stereo":"새 스테레오 복원", "raft":"RAFT-Stereo · 딥러닝 복원",
    "raft_filtered":"RAFT-Stereo · 이전 시점 필터",
}
DARK = "#162837"
PROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class ImageView(tk.Canvas):
    def __init__(self, parent, message, **options):
        super().__init__(parent, bg=DARK, highlightthickness=0, **options)
        self.message = message
        self.frame = self.photo = self.bounds = self.rectangle = None
        self.bind("<Configure>", lambda event: self.draw())

    def set(self, frame, rectangle=None):
        self.frame, self.rectangle = frame, rectangle
        self.draw()

    def draw(self):
        self.delete("all")
        aw, ah = self.winfo_width(), self.winfo_height()
        if self.frame is None:
            self.bounds = None
            self.create_text(aw/2, ah/2, text=self.message, width=max(100,aw-30), fill="#c5d7e4")
            return
        h,w = self.frame.shape[:2]
        scale = min(aw/w,ah/h)
        w,h = max(1,round(w*scale)),max(1,round(h*scale))
        left,top = (aw-w)/2, (ah-h)/2
        image=cv2.resize(self.frame,(w,h),interpolation=cv2.INTER_AREA)
        self.photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),master=self)
        self.create_image(left,top,image=self.photo,anchor="nw")
        self.bounds = left,top,w,h
        if self.rectangle is not None:
            x0,y0,x1,y1 = self.rectangle
            self.create_rectangle(left+w*x0,top+h*y0,left+w*x1,top+h*y1,outline="#e6e37b",width=2)

    def at(self,event):
        if self.bounds:
            x,y,w,h = self.bounds
            return np.clip(((event.x-x)/w,(event.y-y)/h),0,1)
        return None


class DepthLink:
    def __init__(self, config, paths):
        self.events = queue.Queue()
        self.latest = None
        self.state = "idle"
        self.process = subprocess.Popen(
            [config["depth_python"],"-X","utf8","-u",str(HERE/"headfit_depth_bridge.py"),
             config["depth_recorder"],str(paths/"recordings"),str(paths/"d455_calibration.json")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", creationflags=PROCESS_FLAGS,
        )
        threading.Thread(target=self.receive,daemon=True).start()

    def receive(self):
        for line in self.process.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                event = {"event":"message","text":line.strip()}
            if event["event"] == "preview":
                self.latest = event
            else:
                self.events.put(event)
        self.events.put({"event":"state","state":"closed"})

    def send(self, action):
        if self.process.poll() is not None:
            raise RuntimeError("D455 연결 프로세스가 종료됐습니다.")
        self.process.stdin.write(json.dumps({"action":action})+"\n")
        self.process.stdin.flush()
        if action in ("preview","start","stop","calibrate"):
            self.state = "working"


def make_stereo(root,parent,paths,on_save):
    from vendor.stereo.app import Lab

    class StereoPanel(Lab):
        def __init__(self):
            self.auto_cal = False
            self.seen_cal = None
            self.seen_video = None
            self.profile_path = paths / "stereo_calibration.json"
            super().__init__(root,SimpleNamespace(auto_connect=False,demo=None),parent)
            self.output.set(str(paths/"recordings"))
            self.video_cal_status.set("보정 대기 · 기존과 같은 좌우 순서 및 영상 크기로 연결하면 보정 자동 불러오기")

        def profile(self):
            return [self.left.get(),self.right.get(),self.res.get(),self.backend.get()]

        def connect(self):
            previous = self.worker
            super().connect()
            if previous is not self.worker:
                self.auto_cal = True

        def start_video(self,limit_s=None):
            if self.stale or self.cal is None:
                self.log("유효한 보정이 필요합니다. 다시 보정에서 현재 카메라 보정을 불러오거나 계산하세요.")
                return
            super().start_video(limit_s)

        def tick(self):
            super().tick()
            if self.auto_cal:
                try:
                    pair=self.current()
                except ValueError:
                    pass
                else:
                    self.auto_cal=False
                    profile=self.profile()
                    try:
                        saved=read_json(self.profile_path) if self.profile_path.is_file() else {}
                        entry=saved.get("|".join(profile))
                        candidate=Path(entry) if entry else None
                        if candidate is None and profile==["1","2","1920x1080","DSHOW"]:
                            candidate=HERE/"vendor"/"stereo"/"known_good_calibration.npz"
                        if candidate and candidate.is_file():
                            h,w=pair["frames"][0].shape[:2]
                            with np.load(candidate,allow_pickle=False) as fit:
                                if tuple(fit["image_size"]) != (w,h):
                                    raise ValueError("실제 수신 해상도가 저장된 보정과 다릅니다.")
                            self.load_cal(candidate)
                    except (OSError,ValueError,KeyError) as error:
                        self.log(f"자동 보정 불러오기 실패 · {error}")
            if self.cal_path and not self.stale and self.cal_path!=self.seen_cal:
                self.seen_cal=self.cal_path
                try:
                    info=read_json(self.cal_path.with_suffix(".json"))
                    if info.get("screening_target_met"):
                        saved=read_json(self.profile_path) if self.profile_path.is_file() else {}
                        saved["|".join(self.profile())]=str(self.cal_path)
                        write_json(self.profile_path,saved)
                except (OSError,ValueError):
                    pass
            record=self.recorder
            if record and record.done.is_set() and record.result and record.path!=self.seen_video:
                self.seen_video=record.path
                on_save("webcam",record.path)

    return StereoPanel()


class HeadFit:
    def __init__(self, root, config):
        from helmet_section_studio import Studio

        self.root,self.config=root,config
        self.paths=Path(config["data_root"])
        self.paths.mkdir(parents=True,exist_ok=True)
        self.events=queue.Queue()
        self.project,self.data=None,{}
        self.model,self.mesh,self.ar=None,None,None
        self.depth=None
        self.busy=False
        self.closing=False
        self.playback=None
        self.playing=False
        self.play_timer=None
        self.roi,self.drag=None,None
        self.mode=tk.StringVar(value="웹캠 두 대")
        self.display_mode="webcam"
        self.header=tk.StringVar(value="촬영하거나 저장된 녹화를 열어 시작하세요.")
        self.status=tk.StringVar(value="준비됨")
        self.depth_status=tk.StringVar(value="연결 대기 · D455 SDK 보정")
        self.source_label=tk.StringVar(value="녹화 선택 대기")
        self.roi_label=tk.StringVar(value="머리 영역 자동 추정")
        self.orientation=tk.StringVar(value="정면 시작")
        self.webcam_method=tk.StringVar(value=WEB_METHODS.get(config.get("webcam_default"),WEB_METHODS["multiview"]))
        self.method_note=tk.StringVar()
        self.recon_hint=tk.StringVar(value="녹화를 열면 복원 설정을 확인할 수 있습니다.")
        self.artifact=tk.StringVar()
        root.title("HeadFit Studio · 두상 복원과 헬멧 설계")
        root.geometry(f"{min(1450,round(root.winfo_screenwidth()*.94))}x{min(930,round(root.winfo_screenheight()*.90))}")
        root.minsize(1000,660)
        top=tk.Frame(root,bg=DARK,padx=16,pady=11)
        top.pack(fill="x")
        tk.Label(top,text="HeadFit Studio",fg="white",bg=DARK,font=("맑은 고딕",19,"bold")).pack(side="left")
        tk.Label(top,textvariable=self.header,fg="#c1d9e6",bg=DARK,font=("맑은 고딕",9),
                 anchor="w",width=55).pack(side="left",padx=17)
        ttk.Button(top,text="프로젝트 열기",command=self.choose_project).pack(side="right",padx=4)
        ttk.Button(top,text="다시 보정",command=self.recalibrate).pack(side="right",padx=4)
        camera=ttk.Combobox(top,textvariable=self.mode,values=list(MODES),width=18,state="readonly")
        camera.pack(side="right",padx=4)
        camera.bind("<<ComboboxSelected>>",self.change_mode)
        self.tabs=ttk.Notebook(root)
        self.tabs.pack(fill="both",expand=True,padx=8,pady=(8,0))
        self.capture_tab,self.recon_tab,self.edit_tab,self.ar_tab=(ttk.Frame(self.tabs) for _ in range(4))
        for tab,name in zip((self.capture_tab,self.recon_tab,self.edit_tab,self.ar_tab),
                           ("1  촬영","2  복원","3  단면 편집","4  촬영본 AR · STEP")):
            self.tabs.add(tab,text=name)
        self.build_capture()
        self.build_recon()
        self.editor=Studio(root,parent=self.edit_tab)
        root.report_callback_exception=self.editor.callback_error
        self.editor.status.set("복원한 점군이 이 탭에 열립니다.")
        self.editor.export_button.configure(text="2   편집 확정 · AR 준비",command=self.confirm_design)
        self.build_ar()
        ttk.Label(root,textvariable=self.status,anchor="w",padding=(12,6)).pack(fill="x")
        self.activate_mode("webcam")
        root.protocol("WM_DELETE_WINDOW",self.close)
        root.after(100,self.poll)

    def build_capture(self):
        row=ttk.Frame(self.capture_tab,padding=(12,8))
        row.pack(fill="x")
        ttk.Button(row,text="현재 방식의 녹화 열기",command=self.choose_source).pack(side="left")
        ttk.Button(row,text="웹캠 예제 녹화",command=lambda:self.open_example("webcam")).pack(side="right")
        ttk.Button(row,text="D455 예제 녹화",command=lambda:self.open_example("depth")).pack(side="right",padx=5)
        self.stereo_holder=ttk.Frame(self.capture_tab)
        self.stereo=make_stereo(self.root,self.stereo_holder,self.paths,self.capture_saved)
        self.depth_holder=ttk.Frame(self.capture_tab,padding=12)
        row=ttk.Frame(self.depth_holder)
        row.pack(fill="x")
        for label,action in (("미리보기 연결","preview"),("● D455 녹화 시작","start"),("■ 종료 · 저장","stop")):
            ttk.Button(row,text=label,command=lambda a=action:self.depth_command(a)).pack(side="left",padx=(0,6))
        ttk.Label(self.depth_holder,textvariable=self.depth_status).pack(anchor="w",pady=8)
        self.depth_view=ImageView(self.depth_holder,"D455 컬러와 깊이 미리보기")
        self.depth_view.pack(fill="both",expand=True)
        ttk.Label(self.depth_holder,text="머리 전체가 프레임에 들어오도록 맞추고 지그를 부드럽게 돌리세요. "
                  "정면으로 시작하면 이후 앞뒤 방향을 잡기 쉽습니다.").pack(anchor="w",pady=8)

    def build_recon(self):
        top=ttk.Frame(self.recon_tab,padding=12)
        top.pack(fill="x")
        ttk.Label(top,textvariable=self.source_label,font=("맑은 고딕",11,"bold")).pack(anchor="w")
        self.method_row=ttk.Frame(top)
        ttk.Label(self.method_row,text="복원 방식").pack(side="left")
        self.method_combo=ttk.Combobox(self.method_row,textvariable=self.webcam_method,
                                       width=24,state="readonly")
        self.method_combo.pack(side="left",padx=(8,12))
        self.method_combo.bind("<<ComboboxSelected>>",self.change_reconstruction_method)
        ttk.Label(self.method_row,textvariable=self.method_note,wraplength=660).pack(side="left",fill="x",expand=True)
        row=ttk.Frame(top)
        self.region_row=row
        row.pack(fill="x",pady=(8,0))
        self.orientation_picker=ttk.Combobox(row,values=("정면 시작","뒤통수 시작"),
                                             textvariable=self.orientation,state="readonly",width=16)
        self.orientation_picker.pack(side="left")
        self.reset_region_button=ttk.Button(row,text="자동 머리 영역",command=self.reset_roi)
        self.reset_region_button.pack(side="left",padx=5)
        ttk.Label(row,textvariable=self.roi_label).pack(side="left",padx=5)
        self.recon_button=ttk.Button(row,text="3D 복원 시작",command=self.reconstruct,style="Accent.TButton")
        self.recon_button.pack(side="right")
        ttk.Label(top,textvariable=self.recon_hint).pack(anchor="w",pady=(7,0))
        self.first_view=ImageView(self.recon_tab,"촬영본을 열면 첫 프레임이 표시됩니다.")
        self.first_view.pack(fill="both",expand=True,padx=12)
        self.first_view.bind("<ButtonPress-1>",lambda event:setattr(self,"drag",self.first_view.at(event)))
        self.first_view.bind("<ButtonRelease-1>",self.end_roi)
        self.logbox=tk.Text(self.recon_tab,height=7,background=DARK,fg="#dbeaf2",
                            font=("Consolas",10),wrap="word",state="disabled")
        self.logbox.pack(fill="x",padx=12,pady=10)

    def build_ar(self):
        bar=ttk.Frame(self.ar_tab,padding=12)
        bar.pack(fill="x")
        self.ar_button=ttk.Button(bar,text="촬영본 AR 생성",command=self.render_ar,style="Accent.TButton")
        self.ar_button.pack(side="left")
        self.play_button=ttk.Button(bar,text="▶ 재생 / 일시정지",command=self.play)
        self.play_button.pack(side="left",padx=5)
        self.step_button=ttk.Button(bar,text="STEP 내보내기",command=self.export_step)
        self.step_button.pack(side="right")
        ttk.Button(bar,text="프로젝트 폴더",command=lambda:os.startfile(self.project or self.paths)).pack(side="right",padx=5)
        self.ar_view=ImageView(self.ar_tab,"편집을 확정한 뒤 실제 촬영본에 헬멧을 합성할 수 있습니다.")
        self.ar_view.pack(fill="both",expand=True,padx=12)
        ttk.Label(self.ar_tab,textvariable=self.artifact,wraplength=1100,padding=12).pack(anchor="w")

    def stable(self, message=True):
        blocked=self.busy or self.editor.pending or self.stereo.recording_active() or self.stereo.busy
        blocked=blocked or (self.depth is not None and self.depth.state in ("working","recording","calibrating","finishing"))
        if blocked and message:
            self.status.set("진행 중인 촬영이나 계산을 마친 뒤 시도하세요.")
        return not blocked

    def activate_mode(self, mode):
        if mode=="depth":
            if self.display_mode!="depth" and self.stereo.worker and self.stereo.worker.is_alive():
                self.stereo.disconnect()
            self.stereo_holder.pack_forget()
            self.depth_holder.pack(fill="both",expand=True)
        else:
            if self.depth and self.depth.state=="preview":
                self.depth.send("stop")
            self.depth_holder.pack_forget()
            self.stereo_holder.pack(fill="both",expand=True)
        self.display_mode=mode
        self.mode.set(next(label for label,key in MODES.items() if key==mode))

    def change_mode(self, event=None):
        self.activate_mode(MODES[self.mode.get()] if self.stable() else self.display_mode)
        self.tabs.select(self.capture_tab)

    def recalibrate(self):
        if not self.stable():
            return
        self.tabs.select(self.capture_tab)
        if self.display_mode=="webcam":
            self.stereo.tabs.select(1)
            self.status.set("보정판 탭 · 카메라를 고정하고 보정판만 옮겨 정지 촬영한 뒤 새 보정을 계산하세요.")
        elif messagebox.askokcancel("D455 자체 보정","USB 3에 연결하고 평평한 무늬가 보이는 곳에 카메라를 고정하세요. "
                                   "측정은 약 30초 걸립니다. 결과를 동일 장치용으로 이 프로젝트에 기억합니다.",parent=self.root):
            self.depth_command("calibrate")

    def depth_command(self, action):
        if action!="stop" and not self.stable():
            return
        if action=="stop" and (self.depth is None or self.depth.state in ("idle","closed","finishing","calibrating")):
            return
        try:
            if self.depth is None or self.depth.process.poll() is not None:
                self.depth=DepthLink(self.config,self.paths)
            self.depth.send(action)
            self.depth_status.set({"start":"D455 녹화 준비 중…","preview":"D455 연결 중…",
                "calibrate":"D455 자체 보정 중…","stop":"D455 파일 저장 중…"}[action])
        except (OSError,RuntimeError) as error:
            self.problem(error)

    def capture_saved(self, mode, path):
        if not self.closing:
            self.set_source(mode,path)

    def choose_source(self):
        if not self.stable():
            return
        if self.display_mode=="depth":
            path=filedialog.askopenfilename(parent=self.root,title="D455 RGB-D 녹화 열기",
                                            filetypes=[("D455 녹화","*.db3 *.bag")])
        else:
            path=filedialog.askdirectory(parent=self.root,title="left.avi, right.avi와 calibration.npz가 있는 폴더")
        if path:
            self.set_source(self.display_mode,Path(path))

    def open_example(self, mode):
        if self.stable():
            example=self.config["examples"][mode]
            self.set_source(mode,Path(example["path"]),example=example)

    def set_source(self,mode,path,example=None):
        try:
            path=path.resolve(strict=True)
            if mode=="webcam":
                frame=self.webcam_first(path,self.config.get("webcam_default","multiview"))
            example_preset=reference_manifest(path) if mode=="webcam" else None
            self.project=new_directory(self.paths/"projects",mode)
            self.data={"version":1,"mode":mode,"source":str(path),"example":bool(example)}
            self.activate_mode(mode)
            self.clear_outputs()
            self.roi=(example_preset["preview_region"] if example_preset
                      else example.get("roi") if example else None)
            self.orientation.set("뒤통수 시작" if example_preset or (example and example.get("back")) else "정면 시작")
            self.configure_reconstruction_method(mode)
            self.source_label.set(("예제 녹화 · " if example else "촬영 원본 · ")+str(path.name))
            self.header.set(self.source_label.get())
            self.tabs.select(self.recon_tab)
            self.persist()
            if mode=="webcam":
                self.show_first(frame)
            else:
                self.first_view.set(None)
                self.load_depth_first(path)
        except (OSError,ValueError,KeyError,cv2.error) as error:
            self.problem(error)

    def load_depth_first(self, path):
        preview=self.project/"first_frame.jpg"
        if preview.exists():
            self.show_first(cv_read(preview))
        else:
            self.launch("D455 컬러 첫 프레임 확인","depth","headfit_depth.py",
                        (path,preview,"--preview"),lambda:self.show_first(cv_read(preview)))

    def webcam_first(self,path,method):
        recording=read_json(path/"recording.json")
        if not recording.get("complete") or not (path/"right.avi").is_file():
            raise ValueError("완료된 좌우 녹화 폴더를 선택하세요.")
        if method=="raft":
            from headfit_raft_poses import first_virtual_left
            return first_virtual_left(path,recording)
        cap=cv2.VideoCapture(str(path/"left.avi"))
        try:
            actual=tuple(round(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
            ok,frame=cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError("왼쪽 원본 녹화 프레임을 읽지 못했습니다.")
        size,_,_,maps=rectification(path,actual)
        return rectified(frame,size,maps[0])

    def show_first(self, frame):
        self.first_view.set(frame,auto_region(frame,self.roi))
        self.roi_label.set("예제 또는 사용자 지정 영역" if self.roi is not None else "머리 영역 자동 추정")

    def selected_webcam_method(self):
        return next((key for key, label in WEB_METHODS.items() if label==self.webcam_method.get()),
                    "multiview")

    def configure_reconstruction_method(self,mode,preferred=None):
        if mode=="webcam":
            self.method_row.pack(fill="x",before=self.region_row,pady=(8,0))
            self.method_combo.configure(values=list(WEB_METHODS.values()))
            default=WEB_METHODS.get(self.config.get("webcam_default"),WEB_METHODS["multiview"])
            self.webcam_method.set(WEB_METHODS.get(preferred,default))
        else:
            self.method_row.pack_forget()
        self.update_reconstruction_controls()

    def update_reconstruction_controls(self):
        webcam=self.data.get("mode")=="webcam"
        self.method_combo.configure(state="readonly" if webcam and not self.busy else "disabled")
        self.orientation_picker.configure(state="disabled" if self.busy else "readonly")
        self.reset_region_button.state(["disabled" if self.busy else "!disabled"])
        self.recon_hint.set("주변 인물이 함께 잡혔다면 첫 프레임에서 머리만 감싸도록 드래그하세요. 녹화 전체는 보존합니다.")
        if webcam:
            notes = {
                "multiview":"시간이 다른 세 프레임 이상에서 추적한 특징점을 삼각측량합니다.",
                "stereo":"같은 시점의 좌우 영상에서 얻은 깊이 후보를 여러 프레임에 걸쳐 누적합니다.",
                "raft":"Middlebury 모델로 밀집 깊이를 계산하고, 두상 관측점으로 시점 간 위치를 정합합니다. NVIDIA CUDA가 필요합니다.",
                "raft_filtered":"기존 자세 추정과 시점 필터를 사용하는 비교용 방식입니다.",
            }
            self.method_note.set(notes[self.selected_webcam_method()])

    def change_reconstruction_method(self,event=None):
        self.update_reconstruction_controls()
        if self.first_view.frame is not None:
            previous=self.data.get("webcam_method","stereo")
            try:
                self.show_first(self.webcam_first(Path(self.data["source"]),self.selected_webcam_method()))
            except (OSError,ValueError,KeyError,cv2.error) as error:
                self.webcam_method.set(WEB_METHODS[previous])
                self.update_reconstruction_controls()
                self.problem(error)
                return
        self.persist()

    def end_roi(self,event):
        a,b=self.drag,self.first_view.at(event)
        self.drag=None
        if (not self.busy and self.orientation_picker.instate(["!disabled"])
                and a is not None and b is not None and min(np.abs(a-b))>.04):
            self.roi=[*np.minimum(a,b),*np.maximum(a,b)]
            self.show_first(self.first_view.frame)
            self.persist()

    def reset_roi(self):
        if self.first_view.frame is not None and self.reset_region_button.instate(["!disabled"]):
            self.roi=None
            self.show_first(self.first_view.frame)
            self.persist()

    def persist(self):
        if self.project:
            self.data.update(roi=self.roi,back=self.orientation.get()=="뒤통수 시작")
            if self.data["mode"]=="webcam":
                self.data["webcam_method"]=self.selected_webcam_method()
            write_json(self.project/"project.json",self.data)

    def clear_outputs(self):
        self.stop_player()
        self.model=self.mesh=self.ar=None
        self.ar_view.set(None)
        self.artifact.set("")
        self.editor.cloud=self.editor.model=None
        self.editor.result=self.editor.requested=self.editor.view_key=None
        self.editor.source.set("열린 점군 없음")
        self.editor.status.set("복원한 점군이 이 탭에 열립니다.")
        self.editor.summary.set("")
        self.editor.cad_summary.set("")
        self.editor.clear_draft()
        self.editor.control_state()
        self.editor.draw()

    def reconstruct(self):
        if not self.project or not self.stable():
            return
        mode=self.data["mode"]
        destination=new_directory(self.project,"reconstruction")
        args=[self.data["source"],destination]
        method=self.selected_webcam_method() if mode=="webcam" else None
        if mode=="webcam":
            args.extend(("--method",method))
            if method in ("raft","raft_filtered") and self.config.get("raft_root"):
                args.extend(("--raft-root",self.config["raft_root"]))
        region=self.first_view.rectangle
        if region is not None:
            args += ["--roi",*region]
        if self.orientation.get()=="뒤통수 시작":
            args.append("--back")
        self.persist()
        self.launch("3D 복원",mode,f"headfit_{'stereo' if mode=='webcam' else 'depth'}.py",
                    args,lambda:self.load_reconstruction(destination,fresh=True))

    def load_reconstruction(self,folder,fresh=False):
        from helmet_section_model import Design, load_cloud, preview_helmet

        metadata=read_json(folder/"reconstruction.json")
        design=Design(**({} if fresh else self.data.get("design",{})))
        planes={"X":0.,"Y":0.,"Z":58.} if fresh else self.data.get("planes",{"X":0.,"Y":0.,"Z":58.})
        if fresh:
            self.clear_outputs()
            for key in ("design","planes","model","step","ar"):
                self.data.pop(key,None)
        self.data["reconstruction"]=folder.name
        self.persist()

        def compute():
            cloud=load_cloud(folder/metadata["cloud"])
            if self.data.get("model"):
                import cadquery as cq
                from helmet_section_model import Helmet, check_solid
                model_dir=self.project/self.data["model"]
                fit=read_json(model_dir/"model.json")
                body=cq.Shape.importBrep(str(model_dir/"body.brep"))
                cavity=cq.Shape.importBrep(str(model_dir/"cavity.brep"))
                check_solid(body,"저장된 헬멧")
                check_solid(cavity,"저장된 착용 공간")
                model=Helmet(body,cavity,cloud.points,design,0,fit["tested"],fit["notes"],
                             fit["highest_rim"],np.empty((0,3)))
                return cloud,design,planes,model
            return cloud,design,planes,preview_helmet(cloud,design)

        def ready(result):
            self.editor.receive_design(result)
            if self.data.get("model"):
                self.model=result[3]
                self.mesh=self.project/self.data["model"]/"mesh.npz"
            self.tabs.select(self.edit_tab)
            if metadata["mode"]=="webcam":
                method=("이전 저장 관측점" if metadata.get("reference_reused") else
                        WEB_METHODS.get(metadata.get("webcam_method"),WEB_METHODS["stereo"]))
            else:
                method="RGB-D 복원"
            self.editor.source.set(f"{metadata['points']:,}점 · {method}")
            self.status.set(f"{method} 완료 · RGB 점 {metadata['points']:,}개 · 자세 {metadata['tracked_frames']}/{metadata['frame_count']}프레임")

        self.editor.task("관측점으로 초기 헬멧 단면 계산 중…",compute,ready)

    def choose_project(self):
        if not self.stable():
            return
        path=filedialog.askopenfilename(parent=self.root,title="HeadFit project.json 열기",
                                        initialdir=self.paths/"projects",filetypes=[("HeadFit 프로젝트","project.json")])
        if path:
            try:
                self.open_project(Path(path))
            except (OSError,ValueError,KeyError,cv2.error) as error:
                self.problem(error)

    def open_project(self,path):
        data=read_json(path)
        if data.get("version")!=1 or data.get("mode") not in MODES.values():
            raise ValueError("HeadFit 프로젝트 형식을 확인하세요.")
        self.project,self.data=path.parent,data
        self.activate_mode(data["mode"])
        self.clear_outputs()
        self.first_view.set(None)
        self.roi=data.get("roi")
        self.orientation.set("뒤통수 시작" if data.get("back") else "정면 시작")
        preferred=data.get("webcam_method")
        if preferred is None and data["mode"]=="webcam" and data.get("reconstruction"):
            saved=read_json(self.project/data["reconstruction"]/"reconstruction.json")
            preferred=saved.get("webcam_method","multiview" if saved.get("reference_reused") else "stereo")
        self.configure_reconstruction_method(data["mode"],preferred)
        self.source_label.set("촬영 원본 · "+Path(data["source"]).name)
        self.header.set("프로젝트 · "+self.project.name)
        if data.get("ar"):
            folder=self.project/data["ar"]
            if (folder/"ar.json").is_file():
                self.ar=folder
                self.show_ar(folder)
        if data.get("step"):
            self.artifact.set(f"{self.artifact.get()}\nSTEP · {data['step']}")
        if data.get("reconstruction"):
            self.load_reconstruction(self.project/data["reconstruction"])
        else:
            self.tabs.select(self.recon_tab)
        source=Path(data["source"])
        if data["mode"]=="depth" and source.is_file():
            self.load_depth_first(source)
        elif data["mode"]=="webcam" and source.exists():
            self.show_first(self.webcam_first(source,self.selected_webcam_method()))

    def confirm_design(self):
        from helmet_section_model import build_helmet, InterferenceError

        if not self.stable() or self.editor.cloud is None:
            return
        studio=self.editor
        try:
            design=studio.with_draft(studio.read_options())
        except ValueError as error:
            studio.report_problem(error,"편집 확정")
            return
        cloud=studio.cloud
        folder=new_directory(self.project,"model")

        def generate():
            model=build_helmet(cloud,design)
            if model.interference:
                raise InterferenceError(model)
            vertices,faces=model.body.tessellate(.65,.4)
            mesh=trimesh.Trimesh(vertices=[point.toTuple() for point in vertices],faces=faces)
            np.savez_compressed(folder/"mesh.npz",vertices=mesh.vertices,faces=mesh.faces,normals=mesh.vertex_normals)
            if not model.body.exportBrep(str(folder/"body.brep")) or not model.cavity.exportBrep(str(folder/"cavity.brep")):
                raise OSError("편집한 형상을 프로젝트에 저장하지 못했습니다.")
            write_json(folder/"model.json",{"tested":model.tested,"notes":model.notes,"highest_rim":model.highest_rim})
            return model

        def confirmed(model):
            studio.accept_model(model,design)
            self.model,self.mesh=model,folder/"mesh.npz"
            self.stop_player()
            self.ar=None
            self.ar_view.set(None)
            self.data.pop("ar",None)
            self.data.pop("step",None)
            self.data.update(design=asdict(design),planes=studio.plane.copy(),model=folder.name)
            self.persist()
            self.artifact.set(f"편집 확정 · 관측점 {model.tested:,}개와 간섭 검사 통과")
            self.status.set("촬영본 AR을 생성하거나 STEP으로 저장할 수 있습니다.")
            self.tabs.select(self.ar_tab)

        studio.task("3D 솔리드 생성 · 관측점 간섭 검사 중…",generate,confirmed)

    def design_ok(self):
        if not self.stable():
            return False
        try:
            edited=self.editor.with_draft(self.editor.read_options())
            if self.model is None or edited!=self.model.design:
                raise ValueError("단면 편집에서 ‘편집 확정 · AR 준비’를 실행해 주세요.")
            return True
        except ValueError as error:
            self.problem(error)
            self.tabs.select(self.edit_tab)
            return False

    def render_ar(self):
        if not self.design_ok():
            return
        self.stop_player()
        folder=new_directory(self.project,"ar")
        args=[self.project/self.data["reconstruction"],self.mesh,folder,self.config["ar_renderer"]]
        if self.config.get("raft_root"):
            args.extend(("--raft-root",self.config["raft_root"]))
        self.launch("촬영본 AR 합성","webcam","headfit_ar.py",
                    args,
                    lambda:self.finish_ar(folder))

    def finish_ar(self,folder):
        self.ar=folder
        self.data["ar"]=folder.name
        self.persist()
        self.show_ar(folder)
        self.status.set("촬영본 AR 저장 완료")

    def show_ar(self,folder):
        result=read_json(folder/"ar.json")
        preview=folder/"preview.jpg"
        if preview.is_file():
            self.ar_view.set(cv_read(preview))
        kind={"measured RGB-D":"RGB-D 깊이 가림","estimated RAFT-Stereo":"RAFT-Stereo 깊이 가림"}.get(
            result["occlusion"],"왼쪽 영상 · 자세 정합 기반")
        self.artifact.set(f"헬멧 표시 {result['visible_frames']}프레임 · {kind} · {folder/'helmet_AR.mp4'}")

    def play(self):
        if self.ar is None:
            return
        if self.playing:
            self.playing=False
            if self.play_timer:
                self.root.after_cancel(self.play_timer)
                self.play_timer=None
            return
        if self.playback is None:
            self.playback=cv2.VideoCapture(str(self.ar/"helmet_AR.mp4"))
        self.playing=True
        self.next_frame()

    def next_frame(self):
        self.play_timer=None
        if not self.playing or self.playback is None:
            return
        ok,frame=self.playback.read()
        if not ok:
            self.stop_player()
            return
        self.ar_view.set(frame)
        self.play_timer=self.root.after(max(15,round(1000/max(1,self.playback.get(cv2.CAP_PROP_FPS)))),self.next_frame)

    def stop_player(self):
        self.playing=False
        if self.play_timer:
            self.root.after_cancel(self.play_timer)
            self.play_timer=None
        if self.playback is not None:
            self.playback.release()
            self.playback=None

    def export_step(self,destination=None):
        from helmet_section_model import export_step

        if not self.design_ok():
            return
        if destination is None:
            destination=filedialog.asksaveasfilename(parent=self.root,title="헬멧 STEP 내보내기",
                           initialdir=self.project,initialfile="HeadFit_helmet.step",defaultextension=".step",
                           filetypes=[("STEP 솔리드","*.step")])
        if not destination:
            return
        model,cloud,planes=self.model,self.editor.cloud,self.editor.plane.copy()

        def finish(path):
            self.data["step"]=str(path)
            self.data["planes"]=planes
            self.persist()
            self.status.set(f"STEP 재가져오기·체적 재검증 완료 · {path.name}")
            self.artifact.set(f"{self.artifact.get()}\nSTEP · {path}")

        self.editor.task("STEP 저장 · 솔리드와 체적 재검증 중…",
                         lambda:export_step(model,cloud,destination,planes,planes["Z"]),finish)

    def launch(self,label,mode,script,args,success):
        if self.busy:
            return
        python=self.config["depth_python" if mode=="depth" else "cad_python"]
        self.busy=True
        self.update_reconstruction_controls()
        self.status.set(label+" 중…")
        self.log(label)

        def run():
            last=label
            try:
                with subprocess.Popen([python,"-X","utf8","-u",str(HERE/script),*map(str,args)],
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace",
                         creationflags=PROCESS_FLAGS) as child:
                    for line in child.stdout:
                        last=line.strip() or last
                        self.events.put(("log",last))
                    if child.wait():
                        raise RuntimeError(last)
                self.events.put(("done",success))
            except Exception as error:
                self.events.put(("error",error))

        threading.Thread(target=run,daemon=True).start()

    def log(self,line):
        self.logbox.configure(state="normal")
        self.logbox.insert("end",line+"\n")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")

    def problem(self, error):
        self.status.set(str(error))
        self.log(str(error))
        self.editor.report_problem(error,"HeadFit Studio")

    def poll(self):
        while not self.events.empty():
            event,value=self.events.get_nowait()
            if event=="log":
                self.log(value)
                self.status.set(value)
            else:
                self.busy=False
                self.update_reconstruction_controls()
                try:
                    if event=="error":
                        raise value
                    value()
                except Exception as error:
                    self.problem(error)
        if self.depth is not None:
            while not self.depth.events.empty():
                record=self.depth.events.get_nowait()
                event=record["event"]
                if event=="state":
                    self.depth.state=record["state"]
                    if self.depth.state=="recording":
                        self.depth_status.set("녹화 중 · RGB-D 원본과 SDK 보정 저장")
                    elif self.depth.state=="finishing":
                        self.depth_status.set("D455 녹화 파일 마무리 중…")
                elif event=="saved":
                    self.depth_status.set("RGB-D 녹화 저장 완료")
                    self.capture_saved("depth",Path(record["path"]))
                else:
                    self.depth_status.set(record["text"])
                    if event=="error":
                        self.status.set(record["text"])
            packet=self.depth.latest
            if packet:
                self.depth.latest=None
                raw=np.frombuffer(base64.b64decode(packet["jpeg"]),np.uint8)
                self.depth_view.set(cv2.imdecode(raw,cv2.IMREAD_COLOR))
        self.recon_button.state(["!disabled" if self.project and self.stable(False) else "disabled"])
        self.ar_button.state(["!disabled" if self.model and self.stable(False) else "disabled"])
        self.step_button.state(["!disabled" if self.model and self.stable(False) else "disabled"])
        self.play_button.state(["!disabled" if self.ar else "disabled"])
        self.root.after(110,self.poll)

    def close(self):
        if self.busy or self.editor.pending or self.stereo.busy:
            self.status.set("계산이 끝나면 창을 닫을 수 있습니다.")
            return
        self.closing=True
        if self.stereo.recording_active():
            self.stereo.stop_video("window_closed")
            self.root.after(250,self.close)
            return
        if self.depth and self.depth.state in ("working","recording","finishing","calibrating"):
            if self.depth.state=="recording":
                self.depth.send("stop")
            self.root.after(250,self.close)
            return
        self.stop_player()
        if self.depth and self.depth.process.poll() is None:
            self.depth.send("close")
        self.editor.pool.shutdown(wait=False,cancel_futures=True)
        self.stereo.finish_close()


def prepare(config):
    sys.path.insert(0,config["cad_project"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=CONFIG_PATH)
    parser.add_argument("--project",type=Path)
    args=parser.parse_args()
    config=load_config(args.config)
    prepare(config)
    root=tk.Tk()
    studio=HeadFit(root,config)
    if args.project:
        root.after(180,lambda:studio.open_project(args.project))
    root.mainloop()


if __name__=="__main__":
    main()
