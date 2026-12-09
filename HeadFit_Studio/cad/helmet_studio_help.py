"""Contextual editing guides for the helmet section editor."""
from dataclasses import dataclass
from math import ceil, floor
from pathlib import Path
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk

ASSETS = Path(__file__).with_name('studio_help_images')


@dataclass(frozen=True)
class Guide:
    name: str
    why: str
    steps: str
    image: str


GUIDES = {
    'workflow': Guide('단면 변경과 형상 생성', '단면 변경은 선과 옵션을 2D에 반영합니다. STEP 생성은 관통과 관측점 간섭을 검사합니다.',
                      '선 담기로 여러 선을 모으세요. 미리보기에서 윤곽과 수치를 확인한 다음 형상 생성 · STEP을 누르세요.', 'workflow'),
    'roof_gap': Guide('천장선과 하단 림 사이의 높이', '같은 Y에서 천장 Z가 림 Z보다 최소 12 mm 높아야 낮은 천장 형상을 계산할 수 있습니다.',
                      '빨간 점의 천장 Z를 표시된 최소 Z까지 올리세요. 바닥 경계를 바꾸려면 하단 림 도구를 선택하세요. 12 mm는 편집기의 CAD 계산 기준입니다.', 'roof_gap'),
    'roof_range': Guide('천장선의 위치', '이 오류는 X=0 측면에 입력한 천장선에서 발생했어요. 파란 교점은 다른 단면의 편집선이 현재 단면과 만나는 위치입니다.',
                        '문제 위치 보기로 X=0을 열고, 빨간 점을 목록에서 더블클릭한 뒤 허용 Y 범위 안쪽에 다시 찍으세요. 다른 점과 Y 간격은 2 mm 이상 두세요.', 'roof_range'),
    'rim': Guide('하단 림과 재료 범위', '하단 림은 찍은 점을 보간해 헬멧의 아래쪽을 자릅니다. 기존 헬멧의 외피가 닿는 곳까지 모양에 반영돼요.',
                 'X=0에서 같은 Y에 높이 Z를 하나씩 찍으세요. 단면 변경으로 외피가 이어지는지 확인하고, 하단이 끊기면 림선 일부를 낮춰 보세요.', 'workflow'),
    'front': Guide('정면에서 천장과 하단 림 편집', 'Y 정면의 편집선은 선택한 앞뒤 위치에서 천장 또는 하단 림의 좌우 높이를 지정합니다.',
                   '헬멧이 보이는 Y를 고르고 같은 X에 높이 Z를 하나씩 찍으세요. 선 담기와 단면 변경으로 인접 Y 단면까지 확인하세요.', 'workflow'),
    'inner': Guide('수평 착용 내곽', 'Z 높이에서 닫힌 윤곽이 필요합니다. 한쪽에만 점을 찍으면 나머지 방향의 내곽을 결정하기 어렵습니다.',
                   '헬멧의 림 위, 천장 아래 Z를 고르세요. 중심을 둘러싸는 네 방향에서 점을 추가하고 큰 변화는 나누어 적용하세요.', 'inner'),
    'hole': Guide('구멍의 닫힌 윤곽과 관통', '구멍은 교차하지 않는 닫힌 영역으로 잘라냅니다. 윤곽이 벽 밖에 있거나 안쪽까지 닿지 않으면 관통구가 생기지 않습니다.',
                  '둘레를 따라 세 점 이상 찍으세요. X 단면은 좌우 벽을 향하고, Z 단면은 위로 자릅니다. 미리보기에서 벽에 들어오는 위치를 확인하세요.', 'hole'),
    'interference': Guide('관측점과 헬멧 재료의 겹침', '빨간 점은 헬멧 재료 안으로 0.3 mm를 넘게 들어간 3D 관측점을 현재 단면에 투영한 위치입니다.',
                          '빨간 점 주변의 천장을 높이거나 수평 내곽을 넓히세요. 단면 변경으로 확인한 다음 형상 생성을 다시 누르세요.', 'overlap'),
    'ply': Guide('점군 파일과 좌표', '헬멧을 맞추려면 XYZ가 있는 관측점 PLY와 mm 단위가 필요합니다.',
                 '예제 바로 열기로 동작을 확인하세요. 새 점군은 면 없는 PLY로 내보내고 좌우 X, 뒤쪽 +Y, 위쪽 +Z인지 확인하세요.', 'axes'),
    'recording': Guide('녹화 복원 자료', '복원 버튼은 준비된 좌우 영상, 보정·정렬과 특징점 자료를 함께 읽습니다.',
                       '실습 폴더의 촬영, 정렬, 특징자료를 확인하세요. 먼저 작업을 시작하려면 예제 PLY를 열 수 있습니다. 오류 상세의 로그 경로를 확인하세요.', 'axes'),
    'values': Guide('단면 위치와 치수 입력', '단면 좌표와 내곽 여유를 mm 숫자로 입력합니다. 실측 머리둘레는 비교용으로 표시합니다.',
                    '좌표는 −500~500 mm, 내곽 여유는 3~25 mm 범위를 사용하세요. 직접 잰 머리둘레가 없다면 그 칸은 비워두세요.', 'axes'),
    'export': Guide('3D 솔리드와 STEP 검증', '형상 생성은 외피와 내곽으로 솔리드를 만든 뒤 저장한 형상을 다시 읽어 확인합니다.',
                    '최근에 추가한 선 하나를 되돌리고 어느 편집에서 실패하는지 확인하세요. 저장 위치의 쓰기 가능 여부도 확인하세요.', 'workflow'),
    'fallback': Guide('작업 단계 확인', '이 메시지에는 전용 설명이 아직 없습니다. 원래 오류와 실행한 단계는 상세에 남겨 두었습니다.',
                      '실패한 버튼을 확인하고 오류 상세를 복사해 첨부하세요. 예제 단면을 열어 같은 단계에서 문제가 나는지 확인할 수 있습니다.', 'workflow'),
}


def topic_for(error):
    message = str(error)
    if hasattr(error, 'violations') or '천장과 하단 림 사이' in message:
        return 'roof_gap'
    rules = (
        ('interference', ('헬멧 재료와','관측점과 겹치는')),
        ('recording', ('녹화 복원','복원 Python','촬영/','특징자료')),
        ('ply', ('PLY','점군','좌표 기준','기본 단면')),
        ('hole', ('구멍','관통','Vent_','스트랩')),
        ('inner', ('내곽 둘레','기존 윤곽','천장보다 13 mm')),
        ('front', ('정면 편집','정면 안쪽 천장','정면 바깥 천장','정면 하단 림','정면 착용공간','정면 외피')),
        ('rim', ('하단 림','헬멧 하단','림선')),
        ('roof_range', ('천장선','가로 위치','선의 높이')),
        ('values', ('내곽 여유','머리둘레','단면 위치','림 위에')),
        ('export', ('STEP','invalid BREP','connected solid','empty solid','Permission','permission','낮춘 천장','외피','착용공간')),
    )
    return next((code for code, words in rules if any(word in message for word in words)), 'fallback')


def display_error(parent, error=None, *, phase='', reveal=None, show_guide=False):
    key = 'workflow' if error is None else topic_for(error)
    guide = GUIDES[key]
    window = tk.Toplevel(parent)
    window.title('편집기 도움말' if error is None else '단면 편집기 · 작업 확인')
    window.transient(parent)
    outer = ttk.Frame(window, padding=16)
    outer.pack(fill='both', expand=True)
    width = min(590, max(370, parent.winfo_screenwidth()-110))
    ttk.Label(outer,text=guide.name,font=('맑은 고딕',15,'bold')).pack(fill='x')
    raw = '' if error is None else (str(error) or type(error).__name__)
    if phase:
        ttk.Label(outer,text=phase,foreground='#536b79').pack(fill='x',pady=(3,0))
    if error is not None:
        ttk.Label(outer,text=raw.splitlines()[0],wraplength=width).pack(fill='x',pady=(8,0))
        axis = getattr(error, 'plane_axis', None)
        if axis is not None:
            ttk.Label(outer,text=f'오류가 발생한 단면 · {axis} = {error.plane_value:g} mm',
                      foreground='#356e9e',wraplength=width).pack(fill='x',pady=(5,0))
    violations = getattr(error,'violations',())
    if violations:
        minimum = error.minimum
        lines = [f'Y {y:.1f} mm   천장 Z {z:.1f}   림 Z {floor:.1f}   최소 천장 Z {floor+minimum:.1f}'
                 for y,z,floor in violations[:4]]
        detail = '\n'.join(lines)
        if len(violations)>4:
            detail += f'\n외 {len(violations)-4}개 위치'
        ttk.Label(outer,text=detail,foreground='#a13837',wraplength=width).pack(fill='x',pady=(7,0))
        raw += f'\n{detail}'
    outside = getattr(error, 'outside_roof_points', ())
    if outside:
        lower, upper = error.bounds
        lines = [f'허용 Y {ceil(lower*10)/10:.1f} ~ {floor(upper*10)/10:.1f} mm']
        lines.extend(f'{index}번 점   Y {y:.1f} mm   Z {z:.1f} mm' for index,y,z in outside[:4])
        if len(outside) > 4:
            lines.append(f'외 {len(outside)-4}개 점')
        detail = '\n'.join(lines)
        ttk.Label(outer,text=detail,foreground='#a13837',wraplength=width).pack(fill='x',pady=(7,0))
        raw += f'\n{detail}'
    detail_frame = ttk.Frame(outer)
    row = ttk.Frame(outer)
    row.pack(fill='x',side='bottom',pady=(12,0))
    help_button = ttk.Button(row,text='도움이 필요하세요?')
    help_button.pack(side='left')
    ttk.Button(row,text='편집으로 돌아가기',command=window.destroy).pack(side='right')
    if reveal is not None and getattr(error,'points',None) is not None:
        def focus():
            window.destroy()
            reveal(error)
        ttk.Button(row,text='문제 위치 보기',command=focus).pack(side='right',padx=(0,8))
    def expand():
        detail_frame.pack(fill='both',expand=True)
        help_button.state(['disabled'])
        ttk.Label(detail_frame,text=guide.why,wraplength=width).pack(fill='x',pady=(12,7))
        path = ASSETS/f'{guide.image}.png'
        if path.is_file():
            with Image.open(path) as source:
                image = source.copy()
            image.thumbnail((width,235),Image.Resampling.LANCZOS)
            picture = ImageTk.PhotoImage(image,master=window)
            label = ttk.Label(detail_frame,image=picture)
            label.image = picture
            label.pack(anchor='w')
        ttk.Label(detail_frame,text=guide.steps,wraplength=width).pack(fill='x',pady=(7,0))
        if raw:
            def copy():
                parent.clipboard_clear()
                parent.clipboard_append(f'{phase}\n{raw}'.strip())
            ttk.Button(detail_frame,text='오류 상세 복사',command=copy).pack(anchor='w',pady=(7,0))
        window.update_idletasks()
        left = max(0,min(window.winfo_x(),parent.winfo_screenwidth()-window.winfo_reqwidth()-24))
        top = max(0,min(window.winfo_y(),parent.winfo_screenheight()-window.winfo_reqheight()-70))
        window.geometry(f'+{left}+{top}')
    help_button.configure(command=expand)
    window.update_idletasks()
    left = parent.winfo_rootx()+max(20,(parent.winfo_width()-window.winfo_reqwidth())//2)
    top = parent.winfo_rooty()+max(24,(parent.winfo_height()-window.winfo_reqheight())//4)
    window.geometry(f'+{left}+{top}')
    if show_guide or error is None:
        expand()
    window.bind('<Escape>',lambda _:window.destroy())
    window.grab_set()
    window.focus_set()
    return window
