"""Windows desktop editor for an observed point cloud and analytic helmet CAD."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import copy
import json
import os
import subprocess
import sys
import traceback
import tkinter as tk

import numpy as np

from helmet_section_model import (
    AXES, PRESETS, Design, Helmet, InterferenceError, RoofRangeError, build_helmet,
    dimensions, export_step, load_cloud, preview_helmet, section,
)
from helmet_section_preview import guide_intersections
from helmet_studio_help import display_error


HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get('HELMET_STUDIO_HOME', str(HERE / 'studio_outputs')))
EXAMPLE = HERE.parent / 'sample_results/webcam/head_mm.ply'
EXAMPLE_DATASET = HERE.parent / 'samples/webcam'

BG = '#eef2f5'
WHITE = '#ffffff'
INK = '#182a38'
MUTED = '#596b7a'
TEAL = '#08776b'
OUTLINE = '#096b63'
INNER = '#527d99'
POINT = '#c28a45'
GUIDE = '#8b4ccb'
REFERENCE = '#356e9e'
GRID = '#e8eef2'
WARN = '#a04e25'
NAMES = {'X':'Y–Z 측면', 'Y':'X–Z 정면', 'Z':'X–Y 수평'}
TOOLS = {'view':'둘러보기', 'roof':'천장선', 'rim':'하단 림', 'inner':'착용 내곽', 'hole':'구멍 윤곽'}
HINTS = {
    'view':'단면 위치를 바꿔 관측점과 헬멧 안팎선을 살펴보세요.',
    'roof':'중앙 측면에서 원하는 안쪽 천장선을 따라 점을 찍으세요. 2점 이상.',
    'rim':'중앙 측면에서 원하는 하단선을 따라 점을 찍으세요. 앞뒤 위치 Y마다 높이 Z 하나를 지정합니다.',
    'inner':'현재 Z에서 안쪽 단면을 한 바퀴 따라 4점 이상 찍으세요.',
    'hole':'수평 단면은 위로 통과하는 구멍, 측면은 양쪽을 통과하는 구멍이에요. 3점 이상.',
}


def rebuild_example(dataset=EXAMPLE_DATASET):
    now = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = HOME / '복원' / now
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix('.log')
    command = [sys.executable, '-X', 'utf8', str(HERE.parent / 'headfit_stereo.py'),
               str(dataset), str(output), '--method', 'stereo', '--back']
    with log.open('wb') as stream:
        result = subprocess.run(command,
                                stdout=stream, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        raise RuntimeError(f'준비된 녹화 복원을 완료하지 못했어요.\n{log}')
    return load_cloud(output / 'head_mm.ply')


class Studio:
    def __init__(self, root, parent=None):
        self.root = root
        self.parent = root if parent is None else parent
        if parent is None:
            root.title('두상·헬멧 단면 편집기')
            screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
            width, height = min(1470,screen_w-44), min(920,screen_h-98)
            root.geometry(f'{width}x{height}+{max(0,(screen_w-width)//2)}+{max(0,(screen_h-height)//3)}')
            root.minsize(min(1050,width), min(690,height))
            root.configure(background=BG)
            root.protocol('WM_DELETE_WINDOW', self.close)
            root.report_callback_exception = self.callback_error
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.cloud = None
        self.model = None
        self.design = Design()
        self.history = []
        self.plane = {'X':0., 'Y':0., 'Z':58.}
        self.axis = 'X'
        self.tool = 'view'
        self.draft = []
        self.move_index = None
        self.hits = np.empty((0,3))
        self.hit_label = '문제 위치'
        self.last_error = None
        self.result = None
        self.requested = None
        self.view_key = None
        self.zoom = 1.
        self.transform = None
        self.update_token = None
        self.axes_buttons = {}
        self.tool_buttons = {}
        self.preset_buttons = {}
        self.controls = []
        self.status = tk.StringVar(value='예제 점군 또는 PLY를 열어 시작하세요.')
        self.phase = tk.StringVar(value='단면 편집 대기')
        self.source = tk.StringVar(value='열린 점군 없음')
        self.position = tk.StringVar(value='0')
        self.slider = tk.DoubleVar(value=0.)
        self.pad = tk.StringVar(value='8')
        self.measured = tk.StringVar()
        self.standard = tk.BooleanVar(value=True)
        self.projected = tk.BooleanVar(value=False)
        self.show_references = tk.BooleanVar(value=True)
        self.summary = tk.StringVar(value='수평 단면의 둘레와 너비는 점군을 열면 계산해요.')
        self.cad_summary = tk.StringVar()
        self.hint = tk.StringVar(value=HINTS['view'])
        self.cursor = tk.StringVar(value='좌표 · mm')
        self.setup_styles()
        self.build_ui()
        for option in (self.pad,self.measured,self.standard):
            option.trace_add('write',lambda *_:self.update_phase())
        self.control_state()

    def setup_styles(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('.', font=('맑은 고딕', 10), foreground=INK, background=BG)
        style.configure('TButton', padding=(11,8), borderwidth=1, background=WHITE, foreground=INK)
        style.map('TButton', background=[('active','#e0ecee')], foreground=[('disabled','#9aa8b2')])
        style.configure('Primary.TButton', padding=(16,11), background=TEAL, foreground=WHITE, font=('맑은 고딕', 11, 'bold'))
        style.map('Primary.TButton', background=[('disabled','#bccecf'),('active','#056458')], foreground=[('disabled','#f2f7f8'),('active',WHITE)])
        style.configure('Selected.TButton', background='#d6eeea', foreground=TEAL, font=('맑은 고딕', 10, 'bold'))
        style.map('Selected.TButton', background=[('active','#c5e5df')])
        style.configure('TEntry', fieldbackground=WHITE, padding=(6,6))
        style.configure('TCheckbutton', indicatorbackground=WHITE)
        style.configure('Horizontal.TScale', troughcolor='#dbe4e9', background=TEAL)
        style.configure('Horizontal.TProgressbar', background=TEAL, troughcolor='#dbe4e9', bordercolor='#dbe4e9')

    def label(self, parent, text='', *, variable=None, size=10, fg=INK, bg=BG, bold=False, wrap=0):
        return tk.Label(parent, text=text, textvariable=variable, font=('맑은 고딕', size, 'bold' if bold else 'normal'),
                        foreground=fg, background=bg, justify='left', anchor='w', wraplength=wrap)

    def button(self, parent, text, command, *, primary=False, tracked=False):
        button = ttk.Button(parent, text=text, command=command, style='Primary.TButton' if primary else 'TButton')
        if tracked:
            self.controls.append(button)
        return button

    def build_ui(self):
        top = tk.Frame(self.parent, bg=INK, padx=24, pady=15)
        top.pack(fill='x')
        self.label(top, '헬멧 단면 편집기', size=19, fg=WHITE, bg=INK, bold=True).pack(side='left')
        self.label(top, variable=self.source, size=10, fg='#bcd6dd', bg=INK).pack(side='left', padx=(20,0))
        if self.parent is self.root:
            self.button(top, 'PLY 불러오기', self.open_ply, tracked=True).pack(side='right')
            self.button(top, '예제 바로 열기', self.open_example, tracked=True).pack(side='right', padx=(0,8))
            self.button(top, '예제 녹화에서 복원', self.rebuild, tracked=True).pack(side='right', padx=(0,8))

        bottom = tk.Frame(self.parent, bg='#e2eaf0', padx=20, pady=7)
        bottom.pack(side='bottom', fill='x')
        self.progress = ttk.Progressbar(bottom, mode='indeterminate', length=106)
        self.progress.pack(side='right')
        self.button(bottom,'도움말',self.open_help,tracked=True).pack(side='right',padx=10)
        self.label(bottom, variable=self.status, bg='#e2eaf0', fg=MUTED).pack(side='left', fill='x', expand=True)

        workspace = tk.Frame(self.parent, bg=BG, padx=16, pady=14)
        workspace.pack(fill='both', expand=True)
        workspace.rowconfigure(0, weight=1)
        workspace.columnconfigure(0, weight=1)
        main = tk.Frame(workspace, bg=WHITE, highlightthickness=1, highlightbackground='#dce5eb')
        main.grid(row=0, column=0, sticky='nsew', padx=(0,12))
        sidebar = tk.Frame(workspace, bg=BG, width=265)
        sidebar.grid(row=0, column=1, sticky='ns')
        stages = tk.Frame(sidebar,bg=BG)
        stages.pack(side='bottom',fill='x')
        side_scroll = tk.Frame(sidebar,bg=BG)
        side_scroll.pack(fill='both',expand=True)
        side_canvas = tk.Canvas(side_scroll,width=274,height=400,bg=BG,highlightthickness=0)
        side_canvas.pack(side='left',fill='both',expand=True)
        side_bar = ttk.Scrollbar(side_scroll,orient='vertical',command=side_canvas.yview)
        side_bar.pack(side='right',fill='y')
        side_canvas.configure(yscrollcommand=side_bar.set)
        side_body = tk.Frame(side_canvas,bg=BG)
        item = side_canvas.create_window((0,0),window=side_body,anchor='nw')
        side_body.bind('<Configure>',lambda _:side_canvas.configure(scrollregion=side_canvas.bbox('all')))
        side_canvas.bind('<Configure>',lambda event:side_canvas.itemconfigure(item,width=event.width))
        def scroll_options(event):
            child=event.widget
            while child is not None:
                if child==side_canvas:
                    side_canvas.yview_scroll(-1 if event.delta>0 else 1,'units')
                    return
                child=getattr(child,'master',None)
        self.root.bind_all('<MouseWheel>',scroll_options,add='+')

        toolbar = tk.Frame(main, bg=WHITE, padx=12, pady=8)
        toolbar.pack(fill='x')
        for axis in 'XYZ':
            b = self.button(toolbar, f'{axis}  {NAMES[axis]}', lambda a=axis: self.select_axis(a))
            b.pack(side='left', padx=(0,6))
            self.axes_buttons[axis] = b
        self.button(toolbar, '화면 맞춤', self.reset_view).pack(side='right')
        plane = tk.Frame(main, bg=WHITE, padx=13)
        plane.pack(fill='x')
        self.plane_label = self.label(plane, 'X =', bg=WHITE, bold=True)
        self.plane_label.pack(side='left')
        entry = ttk.Entry(plane, textvariable=self.position, width=7)
        entry.pack(side='left', padx=(5,4))
        entry.bind('<Return>', lambda _: self.set_position())
        self.label(plane, 'mm', bg=WHITE, fg=MUTED).pack(side='left')
        self.scale = ttk.Scale(plane, variable=self.slider, from_=-145, to=145, command=self.slide)
        self.scale.pack(side='left', fill='x', expand=True, padx=15)
        ttk.Checkbutton(plane, text='전체 점 투영', variable=self.projected, command=self.draw).pack(side='right')
        ttk.Checkbutton(plane, text='교차 기준', variable=self.show_references, command=self.draw).pack(side='right', padx=(0,8))
        self.canvas = tk.Canvas(main, bg=WHITE, highlightthickness=0, cursor='crosshair')
        self.canvas.pack(fill='both', expand=True, padx=7, pady=(8,0))
        self.canvas.bind('<Configure>', lambda _: self.draw())
        self.canvas.bind('<Button-1>', self.click)
        self.canvas.bind('<Motion>', self.move)
        self.canvas.bind('<MouseWheel>', self.wheel)

        legend = tk.Frame(main, bg=WHITE, padx=14, pady=5)
        legend.pack(fill='x')
        for mark, description, color in [('●','관측점',POINT),('━','헬멧 단면',OUTLINE),('┄','착용 내곽',INNER),('━','편집선',GUIDE)]:
            self.label(legend, mark, fg=color, bg=WHITE, bold=True).pack(side='left')
            self.label(legend, description, fg=MUTED, bg=WHITE).pack(side='left', padx=(4,14))
        self.label(legend, variable=self.cursor, fg=MUTED, bg=WHITE).pack(side='right')
        metrics = tk.Frame(main, bg='#eaf3f1', padx=14, pady=10)
        metrics.pack(fill='x')
        self.label(metrics, variable=self.summary, bg='#eaf3f1', bold=True).pack(fill='x')
        self.label(metrics, variable=self.cad_summary, bg='#eaf3f1', fg=MUTED).pack(fill='x', pady=(3,0))

        presets = tk.Frame(side_body,bg=WHITE,padx=11,pady=8,highlightthickness=1,highlightbackground='#dce5eb')
        presets.pack(fill='x')
        self.label(presets,'헬멧 종류',size=12,bold=True,bg=WHITE).grid(row=0,column=0,columnspan=2,sticky='w')
        for column in range(2):
            presets.columnconfigure(column,weight=1)
        for index, (key, (name, _)) in enumerate(PRESETS.items()):
            button = self.button(presets,name,lambda preset=key:self.select_preset(preset))
            button.grid(row=1+index//2,column=index%2,columnspan=2 if index==2 else 1,
                        sticky='ew',padx=2,pady=(4,0))
            self.preset_buttons[key] = button

        editor = tk.Frame(side_body, bg=WHITE, padx=11, pady=8, highlightthickness=1, highlightbackground='#dce5eb')
        editor.pack(fill='x',pady=(9,0))
        self.label(editor, '단면 편집', size=13, bold=True, bg=WHITE).pack(fill='x', pady=(0,6))
        tool_grid = tk.Frame(editor, bg=WHITE)
        tool_grid.pack(fill='x')
        for index, (tool, text) in enumerate(TOOLS.items()):
            b = self.button(tool_grid, text, lambda kind=tool: self.select_tool(kind), tracked=True)
            b.grid(row=index//2,column=index%2,sticky='ew',padx=2,pady=2)
            tool_grid.columnconfigure(index%2, weight=1)
            self.tool_buttons[tool] = b
        self.label(editor, variable=self.hint, bg=WHITE, fg=MUTED, wrap=234).pack(fill='x', pady=(8,6))
        self.label(editor, '찍은 점 · X / Y / Z (mm)\n더블클릭하여 점 옮기기', bg=WHITE, fg=MUTED).pack(fill='x', pady=(0,3))
        self.points_list = tk.Listbox(editor, height=3, width=25, selectmode='browse', relief='flat', highlightthickness=1,
                                     highlightbackground='#e0e8ed', bg='#f5f8fa', fg=INK, font=('Consolas', 10))
        self.points_list.pack(fill='x')
        self.points_list.bind('<Double-Button-1>', self.arm_point_move)
        actions = tk.Frame(editor, bg=WHITE)
        actions.pack(fill='x', pady=(6,0))
        self.button(actions, '마지막 점 삭제', self.pop_point, tracked=True).pack(side='left')
        self.button(actions, '선 담기', self.apply_draft, tracked=True).pack(side='right')
        history = tk.Frame(editor, bg=WHITE)
        history.pack(fill='x', pady=(5,0))
        self.button(history, '편집 전으로', self.undo, tracked=True).pack(side='left')
        self.button(history, '초안 지우기', self.clear_draft, tracked=True).pack(side='right')

        options = tk.Frame(side_body, bg=WHITE, padx=11, pady=8, highlightthickness=1, highlightbackground='#dce5eb')
        options.pack(fill='x', pady=(9,0))
        self.label(options, '치수와 옵션', size=12, bold=True, bg=WHITE).grid(row=0,column=0,columnspan=2,sticky='w',pady=(0,6))
        self.label(options, '내곽 여유 (mm)', bg=WHITE).grid(row=1,column=0,sticky='w')
        pad_input=ttk.Entry(options,textvariable=self.pad,width=8)
        pad_input.grid(row=1,column=1,sticky='e')
        self.label(options, '실측 머리둘레 (mm)', bg=WHITE).grid(row=2,column=0,sticky='w',pady=(5,0))
        measured_input=ttk.Entry(options,textvariable=self.measured,width=8)
        measured_input.grid(row=2,column=1,sticky='e',pady=(5,0))
        self.holes_input=ttk.Checkbutton(options,text='기본 통풍구·스트랩홀',variable=self.standard)
        self.holes_input.grid(row=3,column=0,columnspan=2,sticky='w',pady=(6,4))
        self.controls.extend([pad_input,measured_input,self.holes_input])
        self.button(options,'저장한 편집값 열기',self.open_design,tracked=True).grid(row=4,column=0,columnspan=2,sticky='ew')
        options.columnconfigure(0,weight=1)
        self.label(stages,variable=self.phase,fg=MUTED,bold=True).pack(fill='x',pady=(8,4))
        self.section_button = self.button(stages,'1   단면 변경',self.apply_options,tracked=True)
        self.section_button.pack(fill='x')
        self.export_button = self.button(stages,'2   형상 생성 · STEP',self.export,primary=True,tracked=True)
        self.export_button.pack(fill='x',pady=(6,0))

    def close(self):
        if self.pending and not self.pending.done():
            self.status.set('현재 계산이 끝난 뒤 창을 닫을 수 있어요.')
            return
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def report_problem(self,error,phase,*,modal=True):
        self.last_error=(error,phase)
        text=str(error) or type(error).__name__
        self.status.set(text.splitlines()[0])
        if getattr(error,'points',None) is not None:
            self.mark_problem(error)
        if modal:
            display_error(self.root,error,phase=phase.rstrip('…'),reveal=self.reveal_problem)

    def mark_problem(self,error):
        self.hits=np.asarray(error.points)
        if isinstance(error, RoofRangeError):
            self.hit_label = '천장선 범위 밖'
        else:
            self.hit_label = '겹침 위치' if isinstance(error,InterferenceError) else '간격 부족 위치'
        self.draw()

    def reveal_problem(self,error):
        axis = getattr(error, 'plane_axis', None)
        if axis is not None:
            value = error.plane_value
            if self.axis != axis or self.plane[axis] != value or self.tool != 'roof':
                if not self.stash_draft():
                    self.status.set('현재 초안을 마무리한 뒤 천장선의 문제 위치를 열어 주세요.')
                    return
                self.plane[axis] = value
                self.select_axis(axis)
                self.select_tool('roof')
            if not self.draft:
                for guide in reversed(self.design.guides):
                    if guide['kind'] == 'roof' and self.match_plane(guide):
                        self.draft = copy.deepcopy(guide['points'])
                        self.update_points()
                        break
            self.status.set('빨간 점의 위치를 확인하고, 점 목록에서 더블클릭해 옮기세요.')
        self.mark_problem(error)

    def open_help(self):
        if self.last_error is None:
            display_error(self.root,show_guide=True)
        else:
            error,phase=self.last_error
            display_error(self.root,error,phase=phase,reveal=self.reveal_problem,show_guide=True)

    def callback_error(self,kind,error,tb):
        traceback.print_exception(kind,error,tb)
        self.report_problem(error,'편집기 화면')

    def control_state(self):
        busy = self.pending is not None
        for button in self.controls:
            button.state(['disabled'] if busy else ['!disabled'])
        for axis, b in self.axes_buttons.items():
            b.configure(style='Selected.TButton' if axis == self.axis else 'TButton')
        for tool, b in self.tool_buttons.items():
            b.configure(style='Selected.TButton' if tool == self.tool else 'TButton')
        for preset, button in self.preset_buttons.items():
            button.configure(style='Selected.TButton' if preset==self.design.preset else 'TButton')
            button.state(['disabled'] if busy or self.cloud is None else ['!disabled'])
        if self.model is None:
            self.export_button.state(['disabled'])
            self.section_button.state(['disabled'])
        self.update_phase()

    def update_phase(self):
        if self.model is None:
            self.phase.set('단면 편집 대기')
            return
        try:
            changed=self.read_options()!=self.model.design or bool(self.draft)
        except ValueError:
            changed=True
        if changed:
            self.phase.set('변경 사항 대기')
        else:
            self.phase.set('3D 형상 단면' if isinstance(self.model,Helmet) else '2D 단면 미리보기')

    def task(self, label, operation, success, on_error=None):
        if self.pending:
            return
        self.status.set(label)
        self.progress.start(12)
        self.pending = self.pool.submit(operation)
        self.control_state()
        def poll():
            if not self.pending.done():
                self.root.after(85, poll)
                return
            future = self.pending
            self.pending = None
            self.progress.stop()
            try:
                value = future.result()
            except Exception as exc:
                if on_error:
                    on_error(exc)
                self.report_problem(exc,label,modal=on_error is None)
            else:
                success(value)
            self.control_state()
            if self.model is not None and self.requested != self.view_key:
                self.schedule_section()
        self.root.after(85, poll)

    def open_example(self):
        self.load(lambda: load_cloud(EXAMPLE), '예제 점군을 읽고 기본 단면을 만드는 중…')

    def open_ply(self):
        name = filedialog.askopenfilename(parent=self.root, title='머리 위가 Z인 mm 단위 PLY', filetypes=[('PLY 점군','*.ply')])
        if name:
            keep = messagebox.askyesno('점군 좌표', '이 프로젝트와 같은 CAD 좌표인 경우 예를 누르세요.\n다른 PLY라면 아니오를 눌러 가운데와 높이 기준을 자동으로 잡으세요.\n앞뒤·위쪽 축은 원본에서 미리 맞춰 주세요.', parent=self.root)
            self.load(lambda: load_cloud(name, normalize=not keep), 'PLY를 읽고 점군에 맞춰 기본 단면을 만드는 중…')

    def rebuild(self):
        self.load(rebuild_example, '예제 좌우 녹화에서 관측점을 다시 복원하는 중…')

    def open_design(self,name=None):
        if name is None:
            name = filedialog.askopenfilename(parent=self.root,title='편집값 JSON 열기',filetypes=[('편집값 JSON','*_편집값.json')])
        if not name:
            return
        def read():
            saved = json.loads(Path(name).read_text(encoding='utf-8-sig'))
            cloud = load_cloud(saved['source_ply'])
            offset = np.asarray(saved['offset_subtracted_xyz_mm'],dtype=float)
            if offset.shape != (3,) or not np.isfinite(offset).all():
                raise ValueError('저장한 좌표 기준을 확인할 수 없어요.')
            cloud = replace(cloud, points=cloud.points-offset, offset=tuple(float(v) for v in offset))
            if self.parent is not self.root and (self.cloud is None
                    or cloud.filename.resolve() != self.cloud.filename.resolve()
                    or cloud.offset != self.cloud.offset):
                raise ValueError('이 편집값은 다른 복원 점군에 연결되어 있어요. 해당 HeadFit 프로젝트에서 열어 주세요.')
            design = Design(**saved['design'])
            values = {axis:float(saved['planes_mm'][axis]) for axis in 'XYZ'}
            if not all(np.isfinite(v) and abs(v)<=500. for v in values.values()):
                raise ValueError('저장한 단면 위치를 확인할 수 없어요.')
            return cloud, design, values, preview_helmet(cloud,design)
        self.task('저장한 편집값과 점군 불러오는 중…',read,self.receive_design)

    def load(self, loader, label):
        default = Design()
        def create():
            cloud = loader()
            return cloud, default, {'X':0., 'Y':0., 'Z':58.}, preview_helmet(cloud,default)
        self.task(label, create, self.receive_design)

    def receive_design(self, data):
        self.cloud, self.design, self.plane, self.model = data
        self.history.clear()
        initial_axis = 'Y' if any(
            g['axis'] == 'Y' and g['kind'] in ('roof', 'rim') for g in self.design.guides
        ) else 'X'
        self.axis = initial_axis
        self.tool = 'view'
        self.hint.set(HINTS['view'])
        self.source.set(f'{len(self.cloud.points):,}점 · {self.cloud.filename.stem}')
        self.show_options()
        self.result = self.requested = self.view_key = None
        self.hits = np.empty((0,3))
        self.last_error = None
        self.clear_draft()
        self.select_axis(initial_axis)
        self.model_status('단면 준비')

    def show_options(self):
        self.pad.set(f'{self.design.clearance:g}')
        measured = self.design.measured_circumference
        self.measured.set('' if measured is None else f'{measured:g}')
        self.standard.set(self.design.standard_holes)
        hole_label = {
            'boxing':'기본 귀 개구·스트랩홀',
            'motorcycle':'기본 스트랩홀',
        }.get(self.design.preset,'기본 통풍구·스트랩홀')
        self.holes_input.configure(text=hole_label)

    def model_status(self, prefix):
        if isinstance(self.model,Helmet):
            details = ' · '.join(self.model.notes) or f'관측점 검사 {self.model.tested:,}개 · 겹침 0'
        else:
            details = ' · '.join(self.model.notes) or '형상 생성 버튼에서 STEP 및 간섭 검사'
        self.status.set(f'{prefix} · {details}')

    def select_axis(self, axis):
        if self.axis != axis:
            if not self.stash_draft():
                return
            if ((self.tool in ('roof','rim') and axis == 'Z')
                    or (self.tool == 'inner' and axis != 'Z')
                    or (self.tool == 'hole' and axis == 'Y')):
                self.tool = 'view'
        self.axis = axis
        self.update_tool_hint()
        self.zoom = 1.
        self.plane_label.configure(text=f'{axis} =')
        self.position.set(f'{self.plane[axis]:g}')
        self.scale.configure(from_=-140 if axis != 'Z' else 0, to=145 if axis != 'Z' else 155)
        self.slider.set(self.plane[axis])
        self.control_state()
        self.schedule_section()
        self.draw()

    def select_tool(self, kind):
        if self.model is None:
            self.status.set('먼저 점군을 열어 주세요.')
            return
        if kind == self.tool:
            return
        if not self.stash_draft():
            return
        if kind in ('roof','rim') and self.axis != 'Y':
            self.plane['X'] = 0.
            self.select_axis('X')
        elif kind == 'inner':
            self.select_axis('Z')
        elif kind == 'hole' and self.axis == 'Y':
            self.select_axis('Z')
        self.tool = kind
        self.update_tool_hint()
        self.control_state()
        self.draw()

    def update_tool_hint(self):
        if self.axis == 'Y' and self.tool in ('roof', 'rim'):
            contour = '안쪽 천장선' if self.tool == 'roof' else '하단 림선'
            self.hint.set(f'이 Y 정면에서 {contour}을 좌우 X 방향으로 2점 이상 찍으세요. 인접 단면과 연결됩니다.')
        else:
            self.hint.set(HINTS[self.tool])

    def slide(self, value):
        value = round(float(value),1)
        self.position.set(f'{value:g}')
        self.set_position()

    def set_position(self):
        try:
            value = float(self.position.get())
            if not np.isfinite(value) or abs(value)>500.:
                raise ValueError
        except ValueError:
            self.report_problem(ValueError('단면 위치는 −500~500 mm 범위의 숫자로 입력하세요.'),'단면 위치',modal=False)
            return
        if self.plane[self.axis] != value:
            if not self.stash_draft():
                self.position.set(f'{self.plane[self.axis]:g}')
                return
            self.plane[self.axis] = value
            self.schedule_section()
            self.draw()

    def schedule_section(self):
        if self.model is None:
            return
        self.requested = (id(self.model), self.axis, self.plane[self.axis], self.plane['Z'])
        if self.update_token:
            self.root.after_cancel(self.update_token)
        self.update_token = self.root.after(125, self.refresh_section)

    def refresh_section(self):
        self.update_token = None
        if self.pending or self.requested == self.view_key:
            return
        key = self.requested
        _, axis, value, height = key
        model = self.model
        def compute():
            if isinstance(model,Helmet):
                shell, cavity = section(model.body,axis,value), section(model.cavity,axis,value)
            else:
                shell, cavity = model.curves(axis,value)
            return shell, cavity, dimensions(model,height)
        def receive(data):
            self.result = data
            self.view_key = key
            self.show_metrics(data[2])
            self.model_status('3D 형상 단면' if isinstance(model,Helmet) else '2D 단면 미리보기')
            self.draw()
        def failed(error):
            self.view_key = key
        self.task(f'{axis} = {value:g} mm 단면 계산 중…', compute, receive, failed)

    def show_metrics(self, info):
        z = info['z_mm']
        approx = info['head_estimate_mm']
        measure = info['entered_circumference_mm']
        measured = f'{measure:.1f} mm (입력값)' if measure is not None else '미입력'
        estimate = '계산할 관측점 부족' if approx is None else f'{approx:.1f} mm (점군·대칭 추정)'
        values = info['observed_widths_mm']
        spans = f'  ·  관측 범위 X {values[0]:.1f} / Y {values[1]:.1f} mm' if values is not None else ''
        self.summary.set(f'Z {z:g} mm  ·  머리둘레 {measured}  ·  추정 {estimate}')
        inner = info['inner_widths_mm']
        if inner is not None:
            cavity = f'착용 내곽 둘레 {info["inner_perimeter_mm"]:.1f} mm · X {inner[0]:.1f} / Y {inner[1]:.1f} mm'
        else:
            cavity = '림과 겹치는 높이 · 내곽 전체 둘레 미표시' if info['partial_at_rim'] else '착용 내곽이 없는 높이'
        self.cad_summary.set(f'{cavity}{spans}  ·  관측 {info["coverage"]}/16 구간')

    def reset_view(self):
        self.zoom = 1.
        self.draw()

    def wheel(self, event):
        self.zoom = np.clip(self.zoom * (1.14 if event.delta > 0 else 1/1.14), .7, 3.4)
        self.draw()

    def draw(self):
        canvas = self.canvas
        canvas.delete('all')
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 80 or height < 70:
            return
        if self.cloud is None:
            canvas.create_text(width/2,height/2,text='예제 또는 PLY를 열면 여기에 단면이 표시돼요.',fill=MUTED,font=('맑은 고딕',12))
            return
        cols = AXES[self.axis]
        axis_index = 'XYZ'.index(self.axis)
        raw = self.cloud.points
        coordinates = raw[:,cols]
        valid = np.abs(raw[:,axis_index] - self.plane[self.axis]) <= 8.
        frame = np.array([[-155., -112.], [155., 166.]]) if self.axis != 'Z' else np.array([[-157., -157.], [157., 157.]])
        lo = np.minimum(frame[0],coordinates.min(axis=0)-12.)
        hi = np.maximum(frame[1],coordinates.max(axis=0)+12.)
        center = (lo+hi)/2
        scale = min((width-105)/np.ptp([lo[0],hi[0]]),(height-64)/np.ptp([lo[1],hi[1]]))*self.zoom
        origin = np.array([(width+26)/2, (height-12)/2])
        self.transform = (center, scale, origin)
        def px(data):
            return (np.asarray(data)-center)*[scale,-scale]+origin
        left, bottom = px(lo)
        right, top = px(hi)
        clip_x = (max(45,left), min(width-10,right))
        clip_y = (max(10,top), min(height-38,bottom))
        for x in np.arange(np.ceil(lo[0]/25)*25, hi[0]+1, 25):
            pos = px((x,0))[0]
            if clip_x[0] <= pos <= clip_x[1]:
                canvas.create_line(pos,clip_y[0],pos,clip_y[1],fill=GRID if x else '#c7d8e2')
                canvas.create_text(pos,clip_y[1]+13,text=f'{x:g}',fill=MUTED,font=('Consolas',9))
        for y in np.arange(np.ceil(lo[1]/25)*25,hi[1]+1,25):
            pos = px((0,y))[1]
            if clip_y[0] <= pos <= clip_y[1]:
                canvas.create_line(clip_x[0],pos,clip_x[1],pos,fill=GRID if y else '#c7d8e2')
                canvas.create_text(clip_x[0]-7,pos,text=f'{y:g}',anchor='e',fill=MUTED,font=('Consolas',9))
        axis_h, axis_v = ['XYZ'[i] for i in cols]
        canvas.create_text((clip_x[0]+clip_x[1])/2,height-7,text=f'{axis_h} (mm)' + ('  ·  앞 ← → 뒤' if axis_h=='Y' else ''),
                           fill=MUTED,font=('맑은 고딕',9))
        canvas.create_text(clip_x[0],8,text=f'{axis_v} (mm)',anchor='nw',fill=MUTED,font=('맑은 고딕',9))
        if self.projected.get() and self.axis != 'Z':
            for x,y in px(coordinates[~valid][::max(1,(~valid).sum()//4000)]):
                canvas.create_oval(x-1,y-1,x+1,y+1,fill='#d8e0e5',outline='')
        near = coordinates[valid]
        for x,y in px(near[::max(1,len(near)//5500)]):
            canvas.create_oval(x-2,y-2,x+2,y+2,fill=POINT,outline='')
        if self.result is not None and self.view_key == self.requested:
            shell, cavity, _ = self.result
            for lines, color, dash, weight in [(cavity,INNER,(4,5),1.3),(shell,OUTLINE,(),2.4)]:
                for line in lines:
                    canvas.create_line(*px(line[:,cols]).ravel(),fill=color,dash=dash,width=weight)
        if self.show_references.get():
            self.plot_cross_guides(px, clip_x, clip_y)
        for guide in self.design.guides:
            if self.match_plane(guide) and not (self.draft and guide['kind'] == self.tool and self.tool != 'hole'):
                self.plot_guide(px,guide['points'],guide['kind'],2)
        self.plot_guide(px,self.draft,self.tool,3)
        error = self.last_error[0] if self.last_error else None
        if getattr(error, 'plane_axis', self.axis) != self.axis or abs(getattr(error, 'plane_value', self.plane[self.axis]) - self.plane[self.axis]) > .15:
            return
        if len(self.hits):
            if isinstance(error, RoofRangeError):
                for bound in error.bounds:
                    x = px((bound,0))[0]
                    if clip_x[0] <= x <= clip_x[1]:
                        canvas.create_line(x,clip_y[0],x,clip_y[1],fill='#a32e37',dash=(4,4))
            for x,y in px(self.hits[:,cols]):
                canvas.create_oval(x-5,y-5,x+5,y+5,fill='#bb3f45',outline=WHITE,width=1)
            units = '점 투영' if isinstance(error, InterferenceError) else '점'
            canvas.create_text(width-14,14,text=f'{self.hit_label} {len(self.hits)}{units}',anchor='ne',fill='#a32e37',font=('맑은 고딕',10,'bold'))

    def plot_cross_guides(self, px, clip_x, clip_y):
        cols = AXES[self.axis]
        canvas = self.canvas
        seen = set()
        for guide in self.design.guides:
            source = guide['axis']
            if source == self.axis:
                continue
            value = float(guide['value'])
            points, segments = guide_intersections(guide, self.axis, self.plane[self.axis])
            if not len(points) and not len(segments):
                continue
            index = cols.index('XYZ'.index(source))
            xy = np.zeros(2)
            xy[index] = value
            position = px(xy)[index]
            source_key = (source, value)
            if source_key not in seen:
                seen.add(source_key)
                if index == 0 and clip_x[0] <= position <= clip_x[1]:
                    canvas.create_line(position, clip_y[0], position, clip_y[1], fill='#b1c5d8', dash=(3,5))
                elif index == 1 and clip_y[0] <= position <= clip_y[1]:
                    canvas.create_line(clip_x[0], position, clip_x[1], position, fill='#b1c5d8', dash=(3,5))
            for segment in segments:
                canvas.create_line(*px(segment[:, cols]).ravel(), fill=REFERENCE, dash=(3,4), width=2)
            labeled = False
            for x,y in px(points[:, cols]):
                if not (clip_x[0] <= x <= clip_x[1] and clip_y[0] <= y <= clip_y[1]):
                    continue
                canvas.create_polygon(x-5,y,x,y-5,x+5,y,x,y+5, fill=WHITE, outline=REFERENCE, width=2)
                if not labeled and guide['kind'] in ('roof', 'rim'):
                    offset = -10 if guide['kind'] == 'roof' else 10
                    label = f"{source}={value:g} {TOOLS[guide['kind']]}"
                    canvas.create_text(x+8,y+offset,text=label,anchor='w',fill=REFERENCE,font=('맑은 고딕',9))
                    labeled = True

    def match_plane(self, guide):
        return guide['axis'] == self.axis and abs(guide['value']-self.plane[self.axis]) < .16

    def plot_guide(self, px, points, kind, size):
        if not points:
            return
        xy = px(points)
        if len(xy) >= 2:
            edge = np.vstack([xy,xy[0]]) if kind in ('inner','hole') and len(xy)>2 else xy
            self.canvas.create_line(*edge.ravel(),fill=GUIDE,width=size)
        for index,(x,y) in enumerate(xy):
            self.canvas.create_oval(x-4,y-4,x+4,y+4,fill=GUIDE,outline=WHITE,width=1)
            if size == 3:
                self.canvas.create_text(x+9,y-9,text=str(index+1),fill=GUIDE,font=('Consolas',9))

    def data_xy(self,event):
        if self.transform is None:
            return None
        center,scale,origin = self.transform
        return (np.array([event.x,event.y])-origin)/[scale,-scale]+center

    def move(self,event):
        data = self.data_xy(event)
        if data is None:
            return
        point = self.xyz(data)
        self.cursor.set(f'X {point[0]:.1f}   Y {point[1]:.1f}   Z {point[2]:.1f} mm')

    def xyz(self,data):
        point = np.zeros(3)
        point[list(AXES[self.axis])] = data
        point['XYZ'.index(self.axis)] = self.plane[self.axis]
        return point

    def click(self,event):
        if self.tool == 'view' or self.model is None or self.pending:
            return
        if self.tool in ('roof','rim') and self.axis == 'X' and self.plane['X'] != 0.:
            self.status.set('천장선과 림선을 그릴 때는 X = 0 mm로 맞춰 주세요.')
            return
        data = self.data_xy(event)
        if data is None:
            return
        point = [round(float(v),2) for v in data]
        if self.move_index is None:
            self.draft.append(point)
        else:
            self.draft[self.move_index] = point
            self.status.set(f'{self.move_index+1}번 점을 옮겼어요. 단면 변경으로 확인하세요.')
            self.move_index = None
        self.hits=np.empty((0,3))
        self.update_points()

    def arm_point_move(self,event):
        if self.draft and not self.pending:
            self.move_index = self.points_list.nearest(event.y)
            self.status.set(f'{self.move_index+1}번 점의 새 위치를 단면에서 클릭하세요.')

    def update_points(self):
        self.points_list.delete(0,'end')
        for point in self.draft:
            x,y,z = self.xyz(point)
            self.points_list.insert('end', f'{x:7.1f} {y:7.1f} {z:7.1f}')
        if self.draft:
            self.points_list.see('end')
        self.update_phase()
        self.draw()

    def pop_point(self):
        if self.draft:
            self.draft.pop()
            self.move_index = None
            self.update_points()

    def clear_draft(self):
        self.draft = []
        self.move_index = None
        self.update_points()

    def with_draft(self,design):
        if not self.draft:
            return design
        minimum = 4 if self.tool == 'inner' else (3 if self.tool == 'hole' else 2)
        if len(self.draft)<minimum:
            raise ValueError(f'{TOOLS[self.tool]}에는 점 {minimum}개 이상이 필요해요. 점을 추가하거나 초안을 지워 주세요.')
        kind = self.tool
        new = {'kind':kind,'axis':self.axis,'value':self.plane[self.axis],'points':copy.deepcopy(self.draft)}
        guides = [g for g in design.guides if not (g['kind']==kind and kind in ('roof','rim','inner') and self.match_plane(g))]
        return replace(design,guides=[*guides,new])

    def stash_draft(self):
        if not self.draft:
            return True
        try:
            design=self.with_draft(self.design)
        except ValueError as exc:
            self.report_problem(exc,'선 담기',modal=False)
            return False
        self.history.append(self.design)
        self.design=design
        self.clear_draft()
        self.status.set(f'{TOOLS[self.tool]} 담음 · 치수와 옵션을 정한 뒤 단면 변경')
        return True

    def apply_draft(self):
        self.stash_draft()

    def read_options(self):
        try:
            pad = float(self.pad.get())
            entered = float(self.measured.get()) if self.measured.get().strip() else None
            if entered is not None and not 300. <= entered <= 850.:
                raise ValueError
        except ValueError:
            raise ValueError('내곽 여유와 머리둘레는 mm 단위 숫자로 입력하세요. 실측 머리둘레는 300~850 mm예요.') from None
        return replace(self.design, clearance=pad, measured_circumference=entered, standard_holes=self.standard.get())

    def apply_options(self):
        if self.model is None or self.pending:
            return
        try:
            design = self.with_draft(self.read_options())
        except ValueError as exc:
            self.report_problem(exc,'단면 변경')
            return
        cloud=self.cloud
        self.task('선과 옵션으로 2D 단면 계산 중…',lambda:preview_helmet(cloud,design),
                  lambda model:self.accept_model(model,design))

    def select_preset(self, preset):
        if self.cloud is None or self.pending or self.design.preset==preset:
            return
        try:
            previous = self.with_draft(self.read_options())
        except ValueError as exc:
            self.report_problem(exc,'헬멧 종류 변경')
            return
        design = replace(previous,preset=preset,guides=[])
        cloud = self.cloud

        def applied(model):
            # Undo restores the prior style, measurements and its guide lines.
            self.design = previous
            self.accept_model(model,design)
            self.model_status(f'{PRESETS[preset][0]} 단면 적용')

        self.task(f'{PRESETS[preset][0]} 단면 계산 중…',lambda:preview_helmet(cloud,design),applied)

    def undo(self):
        if self.draft:
            self.clear_draft()
            return
        if not self.history:
            self.status.set('되돌릴 편집이 없어요.')
            return
        self.design=self.history.pop()
        self.show_options()
        self.status.set('편집을 되돌렸어요 · 단면 변경으로 확인')
        self.control_state()
        self.draw()

    def accept_model(self, model, design):
        if design != self.design:
            self.history.append(self.design)
        self.model=model
        self.design=design
        self.hits=np.empty((0,3))
        self.last_error=None
        self.show_options()
        self.clear_draft()
        self.schedule_section()

    def export(self):
        if self.model is None or self.pending:
            return
        try:
            design=self.with_draft(self.read_options())
        except ValueError as exc:
            self.report_problem(exc,'형상 생성')
            return
        folder = HOME / '생성결과'
        folder.mkdir(parents=True,exist_ok=True)
        name = filedialog.asksaveasfilename(parent=self.root,title='헬멧 STEP 저장',initialdir=folder,
                                           initialfile=datetime.now().strftime('웹캠_헬멧_%Y%m%d_%H%M%S.step'),
                                           defaultextension='.step',filetypes=[('STEP 솔리드','*.step')])
        if name:
            current,cloud,planes=self.model,self.cloud,self.plane.copy()
            def generate():
                model=current if isinstance(current,Helmet) and current.design==design else build_helmet(cloud,design)
                return model,export_step(model,cloud,name,planes,planes['Z'])
            def receive(data):
                model,path=data
                self.accept_model(model,design)
                self.model_status(f'{path.name} 저장 완료')
            self.task('3D 솔리드 생성 · 간섭 검사 · STEP 저장 중…',generate,receive)


def main():
    if sys.platform == 'win32':
        # Keep Tk's window dimensions and CAD canvas coordinates in device pixels.
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    root = tk.Tk()
    root.tk.call('tk', 'scaling', min(1.45, float(root.tk.call('tk', 'scaling'))))
    app = Studio(root)
    if '--project' in sys.argv:
        path=sys.argv[sys.argv.index('--project')+1]
        root.after(200,lambda:app.open_design(path))
    elif '--empty' not in sys.argv:
        root.after(200,app.open_example)
    root.mainloop()


if __name__ == '__main__':
    main()
