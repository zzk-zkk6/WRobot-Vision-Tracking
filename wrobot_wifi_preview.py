"""Send recent camera frames to the ESP32 without blocking on Wi-Fi."""
import queue
import socket
import struct
import threading
import zlib

ROBOT = ("192.168.4.1", 4211)
HEADER = struct.Struct("!4sII")
MAX_BYTES = 24 * 1024
FRAME_INTERVAL = 0.33


class LivePreview:
    def __init__(self):
        self.frames = queue.Queue(maxsize=1)
        self.stopped = threading.Event()
        self.next_capture = 0.0
        self.last_encode_error = None
        self.worker = threading.Thread(target=self.send_frames, daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.worker.join(timeout=1.5)

    def offer(self, frame, now):
        if now < self.next_capture or self.frames.full():
            return
        self.next_capture = now + FRAME_INTERVAL

        try:
            width, height = frame.width(), frame.height()
            scale = min(1, 320 / width, 240 / height)
            if scale < 1:
                frame = frame.resize(max(2, int(width * scale) & ~1), max(2, int(height * scale) & ~1))
            jpeg = frame.to_jpeg(62).to_bytes()
            if len(jpeg) > MAX_BYTES:
                jpeg = frame.to_jpeg(45).to_bytes()
        except (RuntimeError, ValueError) as error:
            if str(error) != self.last_encode_error:
                self.last_encode_error = str(error)
                print(f"WROBOT PREVIEW JPEG ERROR: {error}", flush=True)
            return
        self.last_encode_error = None
        if 4 <= len(jpeg) <= MAX_BYTES:
            self.frames.put_nowait(jpeg)

    def send_frames(self):
        link = None
        try:
            while not self.stopped.is_set():
                try:
                    jpeg = self.frames.get(timeout=0.3)
                except queue.Empty:
                    continue
                try:
                    if link is None:
                        link = socket.create_connection(ROBOT, timeout=1.2)
                        link.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    link.sendall(HEADER.pack(b"JPG1", len(jpeg), zlib.crc32(jpeg)) + jpeg)
                except OSError:
                    if link is not None:
                        link.close()
                        link = None
                    self.stopped.wait(0.5)
        finally:
            if link is not None:
                link.close()
