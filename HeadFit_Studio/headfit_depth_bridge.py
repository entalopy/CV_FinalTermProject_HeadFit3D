"""Run the existing RealSense recorder in its own SDK environment."""

import argparse
import base64
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import pyrealsense2 as rs

from headfit_data import read_json, write_json


def send(kind, **data):
    print(json.dumps({"event":kind,**data},ensure_ascii=False),flush=True)


def device():
    cameras=[d for d in rs.context().query_devices() if "D455" in d.get_info(rs.camera_info.name)]
    if not cameras:
        raise RuntimeError("D455를 찾지 못했습니다. USB 연결을 확인하세요.")
    return cameras[0]


def restore_settings(path):
    if not path.is_file():
        return
    settings=read_json(path)
    camera=device()
    if settings["serial"] != camera.get_info(rs.camera_info.serial_number):
        send("message",text="연결된 D455의 일련번호가 다릅니다. 이 장치의 SDK 보정을 사용합니다.")
        return
    camera.as_auto_calibrated_device().set_calibration_table(settings["table"])
    send("message",text="이 D455에 저장된 재보정값을 이번 연결에 적용했습니다.")


def recalibrate(path):
    camera=device()
    serial=camera.get_info(rs.camera_info.serial_number)
    if camera.supports(rs.camera_info.usb_type_descriptor) and not camera.get_info(rs.camera_info.usb_type_descriptor).startswith("3"):
        raise RuntimeError("D455 자체 보정은 USB 3에 연결해 주세요.")
    cfg=rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.depth,256,144,rs.format.z16,90)
    pipe=rs.pipeline()
    profile=pipe.start(cfg)
    try:
        pipe.wait_for_frames(5000)
        calibrated=profile.get_device().as_auto_calibrated_device()
        args=json.dumps({"calib type":0,"speed":2,"scan parameter":0})
        table,health=calibrated.run_on_chip_calibration(args,30000)
        if not table:
            raise RuntimeError("D455 SDK가 보정표를 반환하지 않았습니다.")
        calibrated.set_calibration_table(table)
        write_json(path,{"serial":serial,"table":list(table),"health":list(health)})
        send("message",text=f"D455 자체 보정 완료 · 상태값 {health[0]:.3f} · 이 장치의 프로젝트 설정에 저장")
    finally:
        pipe.stop()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("recorder_dir",type=Path)
    parser.add_argument("recordings",type=Path)
    parser.add_argument("calibration",type=Path)
    paths=parser.parse_args()
    sys.path.insert(0,str(paths.recorder_dir))
    import recorder
    recorder.RECORDINGS=paths.recordings
    queue_in=queue.Queue()

    def receive():
        for line in sys.stdin:
            try:
                queue_in.put(json.loads(line))
            except ValueError:
                pass
        queue_in.put({"action":"close"})

    threading.Thread(target=receive,daemon=True).start()
    capture=recorder.Capture(on_export=lambda:send("state",state="finishing"))
    last_preview=0.
    while True:
        try:
            command = queue_in.get(timeout=.04 if capture.pipe is not None else .5)
        except queue.Empty:
            command = None
        try:
            if command is not None:
                action=command["action"]
                if action=="close":
                    capture.stop()
                    break
                if action in ("preview","start","calibrate") and capture.bag:
                    raise ValueError("녹화를 저장하고 다음 작업을 시작해 주세요.")
                if action in ("preview","start"):
                    capture.stop()
                    restore_settings(paths.calibration)
                    info=capture.start(record=action=="start")
                    send("state",state="recording" if capture.bag else "preview")
                    send("message",text=f"D455 연결 · {info.get('usb_type_descriptor','USB')} · SDK 보정")
                elif action=="calibrate":
                    capture.stop()
                    send("state",state="calibrating")
                    recalibrate(paths.calibration)
                    send("state",state="idle")
                elif action=="stop":
                    saved=capture.stop()
                    send("state",state="idle")
                    if saved is not None and capture.meta.get("status")=="complete":
                        send("saved",path=str(saved))
            if capture.pipe:
                packet=capture.read()
                if packet and time.monotonic()-last_preview>.14:
                    img,distance=packet
                    img=cv2.resize(img,(850,269),interpolation=cv2.INTER_AREA)
                    ok,encoded=cv2.imencode(".jpg",cv2.cvtColor(img,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,75])
                    if ok:
                        send("preview",jpeg=base64.b64encode(encoded).decode("ascii"),distance_mm=round(distance*1000))
                    last_preview=time.monotonic()
        except Exception as exc:
            capture.stop(error=str(exc))
            send("error",text=str(exc))
            send("state",state="idle")


if __name__=="__main__":
    main()
