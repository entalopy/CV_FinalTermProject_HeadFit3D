"""Local D455 RGB-D recorder. Raw frames and calibration are stored in SDK .db3 files."""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import threading
import time
from datetime import datetime

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parent
RECORDINGS = ROOT / "recordings"


def device_info(device):
    result = {}
    for name in ("name", "serial_number", "firmware_version", "usb_type_descriptor"):
        key = getattr(rs.camera_info, name)
        if device.supports(key):
            result[name] = device.get_info(key)
    return result


def devices():
    return [device_info(d) for d in rs.context().query_devices()]


class Capture:
    def __init__(self, on_export=None):
        self.pipe = None
        self.bag = None
        self.meta = None
        self.previous = {}
        self.on_export = on_export

    def start(self, record=False, high=False):
        self.stop()
        available = [d for d in devices() if "D455" in d.get("name", "")]
        if not available:
            raise RuntimeError("D455를 찾지 못했습니다. USB 3 케이블 연결을 확인하세요.")
        device = available[0]
        config = rs.config()
        config.enable_device(device["serial_number"])
        dw, dh, cw, ch = (1280, 720, 1280, 800) if high else (848, 480, 848, 480)
        fps = 30
        if device.get("usb_type_descriptor", "").startswith("2"):
            if high:
                raise RuntimeError("현재 USB 2 연결입니다. 고해상도 촬영은 USB 3 데이터 케이블/포트로 연결 후 사용하세요.")
            dw, dh, cw, ch, fps = 640, 480, 640, 480, 15
        config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, fps)
        config.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, fps)
        folder = None
        if record:
            RECORDINGS.mkdir(exist_ok=True)
            if shutil.disk_usage(RECORDINGS).free < 3 * 1024**3:
                raise RuntimeError("녹화용 여유 공간이 3 GB 미만입니다.")
            folder = RECORDINGS / datetime.now().strftime("head_%Y%m%d_%H%M%S_%f")
            folder.mkdir()
            self.bag = folder / "capture.db3"
            config.enable_record_to_file(str(self.bag))
        pipe = rs.pipeline()
        try:
            profile = pipe.start(config)
        except Exception:
            self.bag = None
            raise
        self.pipe = pipe
        self.started = time.monotonic()
        self.previous = {}
        self.meta = {
            "started_at": datetime.now().astimezone().isoformat(),
            "device": device, "format": "RealSense SDK ROS2 db3",
            "depth_scale_m": profile.get_device().first_depth_sensor().get_depth_scale(),
            "framesets_observed": 0, "frame_number_gaps": {"depth": 0, "color": 0},
            "streams": [], "status": "recording" if record else "preview",
            "note": "Raw depth/color and SDK calibration are in capture.db3. Color video is exported to color.mp4 on stop (no audio).",
        }
        for stream in profile.get_streams():
            intr = stream.as_video_stream_profile().get_intrinsics()
            self.meta["streams"].append({
                "type": str(stream.stream_type()), "format": str(stream.format()),
                "fps": stream.fps(), "width": intr.width, "height": intr.height,
                "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
                "model": str(intr.model), "coeffs": list(intr.coeffs),
            })
        if folder:
            self.write_meta()
        return device

    def write_meta(self):
        if self.bag and self.meta:
            (self.bag.parent / "capture.json").write_text(
                json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def read(self):
        frames = self.pipe.wait_for_frames(5000)
        depth, color = frames.get_depth_frame(), frames.get_color_frame()
        if not depth or not color:
            return None
        self.meta["framesets_observed"] += 1
        for name, frame in (("depth", depth), ("color", color)):
            number = frame.get_frame_number()
            if name in self.previous:
                self.meta["frame_number_gaps"][name] += max(0, number - self.previous[name] - 1)
            self.previous[name] = number
        # Both panels are independent camera views; only visualization is resized/colored.
        rgb = cv2.cvtColor(np.asanyarray(color.get_data()), cv2.COLOR_BGR2RGB)
        raw = np.asanyarray(depth.get_data())
        meters = raw.astype(np.float32) * self.meta["depth_scale_m"]
        colored = cv2.applyColorMap(np.uint8(np.clip(meters / 1.5, 0, 1) * 255), cv2.COLORMAP_TURBO)
        colored[raw == 0] = 0
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        h, w = raw.shape
        roi = meters[h//2-20:h//2+20, w//2-20:w//2+20]
        valid = roi[roi > 0]
        distance = float(np.median(valid)) if valid.size else 0
        left = cv2.resize(rgb, (600, 380))
        right = cv2.resize(colored, (600, 380))
        cv2.drawMarker(right, (300, 190), (255, 255, 255), cv2.MARKER_CROSS, 24, 1)
        return np.concatenate((left, right), axis=1), distance

    def stop(self, error=None):
        bag = self.bag
        if self.pipe:
            try:
                self.pipe.stop()  # Flush and close the SDK recorder before reporting success.
            except Exception as exc:
                error = str(exc)
            finally:
                self.pipe = None
        if bag and self.meta:
            self.meta.update(duration_seconds=round(time.monotonic() - self.started, 3),
                             finished_at=datetime.now().astimezone().isoformat(),
                             status="error" if error else "complete",
                             file_size_bytes=bag.stat().st_size if bag.exists() else 0)
            if error:
                self.meta["error"] = error
            self.meta["video_status"] = "pending" if not error else "skipped"
            self.write_meta()
            if not error:
                try:
                    if self.on_export:
                        self.on_export()
                    self.meta["video"] = export_color_video(bag)
                    self.meta["video_status"] = "complete"
                except Exception as exc:
                    logging.exception("MP4 export failed; raw recording preserved")
                    self.meta["video_status"] = "error"
                    self.meta["video_error"] = str(exc)
                self.write_meta()
        self.bag = None
        return bag


def export_color_video(path):
    """Export original color frames, preserving elapsed camera time at constant FPS."""
    path = Path(path).resolve()
    output = path.parent / "color.mp4"
    if output.exists():
        return verify_video(output)
    temporary = path.parent / "color.partial.mp4"
    pipe, config = rs.pipeline(), rs.config()
    config.enable_device_from_file(str(path), repeat_playback=False)
    # Request color only: do not discard color frames while synchronizing to depth.
    config.enable_stream(rs.stream.color)
    profile = pipe.start(config)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)
    stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    fps = stream.fps()
    writer = None
    first_stamp, last_number, previous = None, None, None
    written, source_frames = 0, 0
    try:
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (stream.width(), stream.height()))
        if not writer.isOpened():
            raise RuntimeError("MP4 인코더를 열지 못했습니다. 원본 db3는 보존됩니다.")
        while True:
            try:
                frames = pipe.wait_for_frames(2000)
            except RuntimeError:
                if playback.current_status() == rs.playback_status.stopped:
                    break
                raise
            color = frames.get_color_frame()
            if not color or color.get_frame_number() == last_number:
                continue
            last_number = color.get_frame_number()
            stamp = color.get_timestamp()
            if first_stamp is None:
                first_stamp = stamp
            target = round((stamp - first_stamp) * fps / 1000)
            if target < 0 or target - written > fps * 10:
                raise RuntimeError("카메라 타임스탬프가 불연속입니다. 원본은 보존되며 MP4 변환을 중단했습니다.")
            pixels = np.asanyarray(color.get_data())
            fmt = color.profile.format()
            if fmt == rs.format.rgb8:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            elif fmt != rs.format.bgr8:
                raise RuntimeError(f"MP4 변환에서 지원하지 않는 컬러 형식: {fmt}")
            source_frames += 1
            # A missing camera frame must not make the movie run faster.
            while previous is not None and written < target:
                writer.write(previous)
                written += 1
            if target >= written:
                writer.write(pixels)
                written += 1
            previous = pixels.copy()
    finally:
        if writer is not None:
            writer.release()
        pipe.stop()
    if written == 0:
        raise RuntimeError("녹화 원본에 컬러 프레임이 없습니다.")
    result = verify_video(temporary)
    if result["frames"] != written:
        raise RuntimeError("MP4 저장 프레임 수 검증에 실패했습니다. 원본 db3는 보존됩니다.")
    temporary.replace(output)
    result.update(path=str(output), source_color_frames=source_frames,
                  repeated_frames=max(0, written-source_frames), audio=False)
    return result


def verify_video(path):
    reader = cv2.VideoCapture(str(path))
    if not reader.isOpened():
        raise RuntimeError(f"동영상 재생 검증 실패: {path}")
    count = 0
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        width = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise RuntimeError("MP4 프레임 크기가 일정하지 않습니다.")
            count += 1
    finally:
        reader.release()
    if count == 0 or fps <= 0:
        raise RuntimeError("동영상에 재생 가능한 프레임이 없습니다.")
    return {"path": str(path), "frames": count, "fps": fps,
            "width": width, "height": height, "duration_seconds": count / fps,
            "file_size_bytes": Path(path).stat().st_size}


def verify_bag(path):
    pipe, config = rs.pipeline(), rs.config()
    config.enable_device_from_file(str(path), repeat_playback=False)
    profile = pipe.start(config)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)
    count, valid = 0, 0
    try:
        while True:
            try:
                frames = pipe.wait_for_frames(1500)
            except RuntimeError:
                if playback.current_status() == rs.playback_status.stopped:
                    break
                raise
            d, c = frames.get_depth_frame(), frames.get_color_frame()
            if d and c:
                count += 1
                valid += int(np.count_nonzero(np.asanyarray(d.get_data())))
    finally:
        pipe.stop()
    if count < 1 or valid == 0:
        raise RuntimeError("녹화 파일에서 유효한 RGB-D 프레임을 읽지 못했습니다.")
    return {"path": str(path), "rgbd_framesets_replayed": count, "valid_depth_pixels": valid}


def gui(auto_preview=True):
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title("D455 머리 3D 복원 · RGB + Depth + MP4 녹화")
    root.geometry("1240x620")
    root.minsize(1000, 580)
    commands, events = queue.Queue(), queue.Queue()
    latest = queue.Queue(maxsize=1)
    state = {"mode": "idle", "closing": False, "countdown": None, "seconds": 0, "device": ""}

    def worker():
        cap = Capture(on_export=lambda: events.put(("exporting", "원본 저장 완료 · 컬러 MP4 생성 및 재생 검증 중…")))
        active = False
        last_preview = 0.0
        while True:
            try:
                command, high = commands.get(timeout=0.02 if active else 0.2)
            except queue.Empty:
                command = None
            try:
                if command in ("close", "stop"):
                    saved = cap.stop()
                    active = False
                    if saved and cap.meta.get("status") == "error":
                        events.put(("error", cap.meta.get("error", "파일 종료 오류") + f"\n파일: {saved}"))
                    elif saved and cap.meta.get("video_status") == "error":
                        events.put(("error", "원본 db3 저장 완료. MP4 생성 실패: " + cap.meta["video_error"] + f"\n파일: {saved}"))
                    elif saved:
                        events.put(("saved", str(saved)))
                    else:
                        events.put(("idle", "카메라 정지"))
                    if command == "close":
                        events.put(("closed", ""))
                        return
                elif command in ("preview", "record"):
                    info = cap.start(record=command == "record", high=high)
                    active = True
                    events.put((command, info.get("name", "D455") + " · USB " + info.get("usb_type_descriptor", "?")))
                if active:
                    data = cap.read()
                    if data and time.monotonic() - last_preview > 0.09:
                        last_preview = time.monotonic()
                        if latest.full():
                            try:
                                latest.get_nowait()
                            except queue.Empty:
                                pass
                        latest.put_nowait((data, time.monotonic() - cap.started,
                                          cap.bag.stat().st_size if cap.bag and cap.bag.exists() else 0))
                    if cap.bag and shutil.disk_usage(RECORDINGS).free < 1024**3:
                        raise RuntimeError("남은 공간이 1 GB 미만이라 녹화를 종료했습니다.")
            except Exception as exc:
                logging.exception("Capture failure")
                saved = cap.stop(error=str(exc))
                active = False
                events.put(("error", str(exc) + (f"\n부분 녹화 파일: {saved}" if saved else "")))

    ttk.Label(root, text="머리는 고정 · 카메라만 천천히 이동 · 얼굴까지 60–80 cm", font=("Malgun Gothic", 16, "bold")).pack(pady=(12, 4))
    ttk.Label(root, text="왼쪽: 컬러    |    오른쪽: 깊이 (검정 = 깊이 없음)    |    중앙 거리 표시는 오른쪽 십자선 주변 기준").pack()
    preview = ttk.Label(root, anchor="center", text="미리보기 시작을 누르세요.")
    preview.pack(fill="both", expand=True, padx=16, pady=8)
    status = tk.StringVar(value="준비됨 · RealSense Viewer 등 카메라를 사용하는 다른 프로그램은 닫아 주세요.")
    ttk.Label(root, textvariable=status, font=("Malgun Gothic", 12)).pack(pady=4)
    controls = ttk.Frame(root)
    controls.pack(pady=8)
    quality = tk.BooleanVar(value=False)

    def send(mode):
        state["mode"] = "busy"
        commands.put((mode, quality.get()))
        update_buttons()

    def countdown(n=5):
        if state["closing"]:
            return
        state["mode"] = "countdown"
        update_buttons()
        if n:
            status.set(f"{n}초 후 녹화 시작 · 정면을 보고 자세를 고정하세요.")
            state["countdown"] = root.after(1000, lambda: countdown(n-1))
        else:
            state["countdown"] = None
            status.set("녹화 스트림 준비 중…")
            send("record")

    def stop():
        if state["countdown"]:
            root.after_cancel(state["countdown"])
            state["countdown"] = None
        status.set("종료 및 파일 저장 중…")
        send("stop")

    def open_folder():
        RECORDINGS.mkdir(exist_ok=True)
        os.startfile(RECORDINGS)

    preview_btn = ttk.Button(controls, text="1. 미리보기 시작", command=lambda: send("preview"))
    preview_btn.grid(row=0, column=0, padx=6)
    record_btn = ttk.Button(controls, text="2. 녹화 시작 (R)", command=countdown)
    record_btn.grid(row=0, column=1, padx=6)
    stop_btn = ttk.Button(controls, text="3. 정지 · 저장 (S)", command=stop)
    stop_btn.grid(row=0, column=2, padx=6)
    ttk.Button(controls, text="저장 폴더 열기", command=open_folder).grid(row=0, column=3, padx=6)
    quality_btn = ttk.Checkbutton(controls, text="고해상도 (파일 큼)", variable=quality)
    quality_btn.grid(row=0, column=4, padx=6)
    ttk.Label(root, text="자동 저장: color.mp4 (무음 영상) + capture.db3 (3D 원본) + capture.json  ·  정지 후 MP4 생성 완료까지 기다려 주세요.").pack(pady=(0, 10))

    def update_buttons():
        mode = state["mode"]
        preview_btn.configure(state="normal" if mode == "idle" else "disabled")
        record_btn.configure(state="normal" if mode in ("idle", "preview") else "disabled")
        stop_btn.configure(state="normal" if mode in ("preview", "record", "countdown") else "disabled")
        quality_btn.configure(state="normal" if mode == "idle" else "disabled")

    def poll():
        while not events.empty():
            kind, message = events.get_nowait()
            if kind == "closed":
                root.destroy()
                return
            if kind in ("preview", "record", "idle"):
                state["mode"] = kind
                if kind in ("preview", "record"):
                    state["device"] = message
                status.set(message)
                if kind == "record":
                    root.bell()
            elif kind == "saved":
                state["mode"] = "idle"
                status.set("저장 완료 · " + str(Path(message).parent.name) + " / color.mp4 + capture.db3")
                preview.configure(image="", text="저장 완료. 다음 촬영은 미리보기 시작을 누르세요.")
            elif kind == "exporting":
                state["mode"] = "busy"
                status.set(message)
            elif kind == "error":
                state["mode"] = "idle"
                status.set("카메라 오류 · 연결 상태를 확인하고 다시 시작하세요.")
                if not state["closing"]:
                    messagebox.showerror("D455 녹화 오류", message)
            update_buttons()
        if not latest.empty():
            (pixels, distance), elapsed, size = latest.get_nowait()
            if state["mode"] in ("preview", "record", "countdown"):
                im = Image.fromarray(pixels)
                im.thumbnail((max(900, root.winfo_width()-32), 380))
                preview.image = ImageTk.PhotoImage(im)
                preview.configure(image=preview.image, text="")
            if state["mode"] in ("preview", "record"):
                label = "● 녹화 중" if state["mode"] == "record" else "미리보기 · 저장되지 않음"
                dist = f"{distance*100:.0f} cm" if distance else "측정 없음"
                status.set(f"{label}  |  {elapsed:.0f}초  |  중앙 거리 {dist}  |  {size/1024**2:.0f} MB  |  {state['device']}")
        root.after(50, poll)

    def close():
        if state["closing"]:
            return
        state["closing"] = True
        if state["countdown"]:
            root.after_cancel(state["countdown"])
        state["mode"] = "busy"
        update_buttons()
        status.set("파일을 안전하게 저장하고 종료하는 중…")
        commands.put(("close", False))

    root.bind("r", lambda _: countdown() if state["mode"] in ("idle", "preview") else None)
    root.bind("s", lambda _: stop() if state["mode"] in ("preview", "record", "countdown") else None)
    root.protocol("WM_DELETE_WINDOW", close)
    threading.Thread(target=worker, daemon=True).start()
    update_buttons()
    root.after(50, poll)
    if auto_preview:
        root.after(350, lambda: send("preview"))
    root.mainloop()


def main():
    logging.basicConfig(filename=ROOT / "recorder.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--test", type=float, metavar="SECONDS")
    parser.add_argument("--high", action="store_true")
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--export-video", type=Path, metavar="DB3")
    parser.add_argument("--no-preview", action="store_true", help="Open GUI without opening camera")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(devices(), ensure_ascii=False, indent=2))
    elif args.verify:
        print(json.dumps(verify_bag(args.verify), indent=2))
    elif args.export_video:
        result = export_color_video(args.export_video)
        meta_path = args.export_video.parent / "capture.json"
        if meta_path.exists():
            metadata = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            metadata.update(video=result, video_status="complete")
            meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    elif args.test:
        cap = Capture()
        try:
            cap.start(record=True, high=args.high)
            while time.monotonic() - cap.started < args.test:
                cap.read()
        except BaseException as exc:
            cap.stop(error=str(exc))
            raise
        bag = cap.stop()
        result = verify_bag(bag)
        result["video"] = verify_video(bag.parent / "color.mp4")
        (bag.parent / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    else:
        gui(auto_preview=not args.no_preview)


if __name__ == "__main__":
    main()
