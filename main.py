"""WRobot Person Track, MaixCAM Pro. No commands are sent to the chassis."""
import os
import signal
import sys
import socket
import time
import json
from maix import app, camera, display, image, nn, tracker, touchscreen
from tracking import CENTER, allowed, Selector, limited_by_travel
from control import MotorLoop, MAX_AGE
from face_aim import FaceAim, match_faces, needs_second_pass, combine_faces, can_skip_body
from gimbal import Gimbal
from wrobot_wifi_preview import LivePreview

ROBOT = ("192.168.4.1", 4210)
STATUS = "/tmp/wrobot_follow_status.json"  # RAM only; no frames or biometric data
HANDOFF = "/tmp/wrobot_follow_handoff.json"
BUTTON_W, BUTTON_H = 86, 32
stopping = False


def stop(*_):
    global stopping
    stopping = True


def load_detector():
    for filename,name in (("yolov8n.mud","YOLOv8"), ("yolov5s.mud","YOLOv5")):
        path = "/root/models/" + filename
        cls = getattr(nn,name,None)
        if cls is not None and os.path.isfile(path):
            detector = cls(model=path, dual_buff=False)
            labels = [s.strip().lower() for s in detector.labels]
            if "person" in labels:
                print("PERSON FOLLOW", filename, flush=True)
                return detector, labels.index("person")
    raise RuntimeError("Person detector not installed")


class Heartbeat:
    def __init__(self, sock):
        self.sock = sock
        sock.setblocking(False)
        self.last_ack, self.next_tx = -10., 0.

    def tick(self, now):
        if now >= self.next_tx:
            try:
                self.sock.sendto(b"CAM:READY\n", ROBOT)
            except OSError:
                pass
            self.next_tx = now + .5
        for _ in range(4):
            try:
                msg, peer = self.sock.recvfrom(32)
            except OSError:
                break
            if peer == ROBOT and msg == b"CAM:ACK\n":
                self.last_ack = now
        return now - self.last_ack < 2.


def active_people(det, person_id, tracking, frame):
    people = [tracker.Object(o.x, o.y, o.w, o.h, o.class_id, o.score)
              for o in det.detect(frame, conf_th=.35, iou_th=.45)
              if o.class_id == person_id and o.w > 0 and o.h > 0]
    tracks = tracking.update(people)
    w,h = frame.width(),frame.height()
    boxes = {}
    if people:
        for tr in tracks:
            if tr.lost or not tr.history:
                continue
            b = tr.history[-1]
            x,y = max(0,b.x), max(0,b.y)
            bw,bh = min(w,b.x+b.w)-x, min(h,b.y+b.h)-y
            if bw >= 6 and bh >= 12:
                boxes[tr.id] = (x/w, y/h, bw/w, bh/h)
    return boxes


def detect_faces(det, frame):
    w, h = frame.width(), frame.height()
    faces = []
    for o in det.detect(frame, conf_th=.5, iou_th=.4):
        x,y = max(0,o.x), max(0,o.y)
        bw,bh = min(w,o.x+o.w)-x, min(h,o.y+o.h)-y
        if bw >= 8 and bh >= 9:
            faces.append((x/w, y/h, bw/w, bh/h, float(o.score)))
    return faces


def overlay(frame, active, key, state, online, paused, can_touch, face, errors):
    w,h = frame.width(), frame.height()
    green, amber, white = image.COLOR_GREEN, image.COLOR_YELLOW, image.COLOR_WHITE
    for i,(x,y,bw,bh) in active.items():
        col = green if i == key else white
        left,top = round(x*w),round(y*h)
        frame.draw_rect(left,top,round(bw*w),round(bh*h),col,thickness=2 if i==key else 1)
        frame.draw_string(left+2, min(h-19,max(34,top+2)), "#"+str(i), col)
    if face is not None:
        x,y,bw,bh = face[:4]
        frame.draw_rect(round(x*w), round(y*h), round(bw*w), round(bh*h), amber, thickness=2)
    if errors is not None:
        u,v = errors
        frame.draw_circle(round((u+.5)*w), round((v+.5)*h), 4,
                          amber if face is not None else green, thickness=2)
    frame.draw_line(w//2-6,h//2,w//2+6,h//2,white)
    frame.draw_line(w//2,h//2-6,w//2,h//2+6,white)
    frame.draw_rect(0,0,w,24,image.COLOR_BLACK,thickness=-1)
    frame.draw_string(5,4,state,green if state == "FACE" else amber)
    if online:
        frame.draw_string(w-BUTTON_W-42,4,"LINK",green)
    if can_touch:
        frame.draw_rect(w-BUTTON_W,0,BUTTON_W,BUTTON_H,green if paused else white,thickness=-1)
        frame.draw_string(w-BUTTON_W+10,7,"RESUME" if paused else "PAUSE",image.COLOR_BLACK)


def save_status(data, path=STATUS):
    try:
        with open(path+'.new','w') as f:
            json.dump(data,f)
        os.replace(path+'.new',path)
    except OSError:
        pass


def initial_pulses(now):
    # Carry over known commands during a quick app update, never across a reboot.
    try:
        with open(HANDOFF) as f:
            data = json.load(f)
        os.unlink(HANDOFF)
        us = data["us"]
        if (data["pwm"] is True and 0 <= now - data["t"] <= 20 and len(us) == 2
                and all(allowed(i, v) for i,v in enumerate(us))):
            return tuple(us)
    except (OSError, TypeError, KeyError, ValueError):
        pass
    return (CENTER, CENTER)


def main():
    # Allow the PWM worker to run between camera and native inference calls.
    if hasattr(sys, "setswitchinterval"):
        sys.setswitchinterval(.001)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    det,person = load_detector()
    face_det = nn.YOLOv8(model="/root/models/yolov8n_face.mud", dual_buff=False)
    rescue = nn.Retinaface(model="/root/models/retinaface.mud", dual_buff=False)
    last_body, last_capture, last_face = {}, -1., None
    second_passes = rescued = retry_after = 0
    aim = FaceAim()
    tracking = tracker.ByteTracker(20, .4, .6, .8, 3)
    cam = camera.Camera(det.input_width(),det.input_height(),det.input_format())
    screen = display.Display()
    try:
        touch = touchscreen.TouchScreen()
    except Exception as exc:
        print("No touch:", exc, flush=True)
        touch = None
    motor = MotorLoop(Gimbal(), lambda: stopping)
    # Check the warm handoff at launch, even if the first person appears later.
    startup_pose = initial_pulses(time.monotonic())
    select = Selector()
    was_pressed = paused = False
    armed = fault = False
    frames = hits = face_hits = consecutive = 0
    previous = None
    started = time.monotonic()
    next_log = started
    stats = dict(pid=os.getpid(), version="1.4.2", face_model="yolov8n_face+retinaface")
    with LivePreview() as preview, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        heartbeat = Heartbeat(sock)
        try:
            while not stopping and not app.need_exit():
                capture = time.monotonic()
                frame = cam.read()
                if frame is None:
                    motor.observe(None, None, False, "BODY", capture)
                    consecutive = 0
                    time.sleep(.01)
                    continue
                frames += 1
                if armed:
                    time.sleep(0)
                faces = detect_faces(face_det, frame)
                if can_skip_body(capture-last_capture, last_body, select.target, last_face, faces):
                    active = last_body
                    last_body = {}
                else:
                    if armed:
                        time.sleep(0)
                    active = active_people(det, person, tracking, frame)
                    last_body, last_capture = dict(active), capture
                first = match_faces(active, faces)
                original_faces = len(faces)
                retry = (frames >= retry_after and
                         needs_second_pass(active, select.target, faces, first))
                if retry:
                    if armed:
                        time.sleep(0)
                    second_passes += 1
                    extra = detect_faces(rescue, frame)
                    faces = combine_faces(faces, extra)
                    retry_after = frames + (1 if extra else 3)
                had_bodies = bool(active)
                now = time.monotonic()
                if stopping or app.need_exit():
                    break
                if now-capture >= MAX_AGE:
                    active, faces = {}, []
                matched = aim.attach(now, active, faces, select)
                w,h = frame.width(),frame.height()
                if touch is not None:
                    try:
                        tx,ty,down = touch.read()
                        if down and not was_pressed:
                            u,v = image.resize_map_pos_reverse(w,h,screen.width(),screen.height(),
                                    image.Fit.FIT_CONTAIN,tx,ty)[:2]
                            if w-BUTTON_W <= u < w and 0 <= v < BUTTON_H:
                                paused = not paused
                            elif 0 <= u < w and 0 <= v < h:
                                select.pick(now,active,u/w,v/h)
                        was_pressed = down
                    except Exception as exc:
                        print("Touch unavailable:",exc,flush=True)
                        touch = None
                key = select.choose(now,active,matched)
                consecutive = (consecutive + 1 if key == previous else 1) if key is not None else 0
                previous = key
                face = matched.get(key)
                last_face = face
                if retry and face is not None and key not in first and (had_bodies or not original_faces):
                    rescued += 1
                errors = (aim.aim(now, key, active[key], face, motor.position()[1])
                          if key is not None else None)
                hits += int(key is not None)
                face_hits += int(face is not None)
                ready = consecutive >= 3 and not paused
                if not armed and not fault and ready:
                    try:
                        motor.start(startup_pose)
                        armed = True
                        consecutive = 0
                        ready = False
                        print("PWM ACTIVE A19/7 A18/6", motor.position(), flush=True)
                    except Exception as exc:
                        fault = True
                        print("PWM ERROR:",exc,flush=True)
                if armed:
                    motor.observe(key, errors, ready, "FACE" if face else "BODY", capture)
                    if motor.fault is not None:
                        fault,armed = True,False
                limited = limited_by_travel(motor.position(), errors)
                if fault:
                    state = "PWM ERROR"
                elif paused:
                    state = "PAUSED"
                elif key is None:
                    state = "LOST" if select.target is not None else "SEARCH"
                elif not ready:
                    state = "LOCK"
                else:
                    state = ("FACE" if face is not None else "BODY") + (" LIMIT" if limited else "")
                online = heartbeat.tick(now)
                overlay(frame,active,key,state,online,paused,touch is not None,face,errors)
                screen.show(frame)
                preview.offer(frame,now)
                if now >= next_log:
                    stats.update(motor.stats())
                    stats.update(t=round(now,2),frames=frames,hits=hits,state=state,id=key,
                                 face_hits=face_hits,faces=len(faces),score=round(face[4],2) if face else None,
                                 second_passes=second_passes, rescued=rescued,
                                 pwm=armed, link=online,
                                 screen=[screen.width(),screen.height()],frame=[w,h],touch=touch is not None,
                                 box_height_pct=round(active[key][3]*100,1) if key is not None else None,
                                 err_pct=[round(x*100,1) for x in errors] if errors else None,
                                 fps=round(frames/max(.01,now-started),1))
                    save_status(stats)
                    next_log = now + .4
        finally:
            motor.close()
            if armed and not fault and motor.fault is None:
                save_status(dict(t=time.monotonic(),pwm=True,us=motor.position()),HANDOFF)
            save_status(dict(pid=os.getpid(),state="STOPPED",pwm=False))


if __name__ == "__main__":
    main()
