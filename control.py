"""Latest-frame control. A single worker owns all PWM writes after arming."""
import math
import threading
import time
from tracking import CENTER, DEAD, Follower, allowed, clamp

PERIOD = .020
MAX_AGE = .140                  # reject slow results when they first arrive
FRESH_FOR = .120                # timeout from arrival of the last valid result
CAPTURE_TTL = .180              # hard expiry from start of capture
LOOKAHEAD = .060                # seconds of image motion, never added per tick


class FollowControl:
    def __init__(self, initial=(CENTER, CENTER), horizon=LOOKAHEAD):
        if len(initial) != 2 or not all(allowed(i,v) for i,v in enumerate(initial)):
            raise ValueError("invalid initial pulses")
        self.drive = Follower()
        self.drive.pos[:] = initial
        self.horizon = clamp(horizon, 0., LOOKAHEAD)
        self.stale_stops = self.prediction_frames = 0
        self.last_tick = None
        self.last_seen = -math.inf
        self.expires = -math.inf
        self.hold()

    def hold(self):
        self.key = self.source = self.measurement = self.error = None
        self.slope = (0., 0.)
        self.drive.reset_filter()

    def observe(self, now, target_id, error, ready=True, source="FACE", captured_at=None):
        stamp = now if captured_at is None else captured_at
        if (not ready or target_id is None or error is None or len(error) != 2
                or not math.isfinite(now) or not math.isfinite(stamp)
                or not 0 <= now-stamp < MAX_AGE or stamp <= self.last_seen
                or not all(math.isfinite(e) and abs(e) <= .51 for e in error)):
            self.hold()
            return
        dt = stamp - self.last_seen
        if target_id != self.key or dt >= MAX_AGE or now >= self.expires:
            self.hold()
        # Estimate relative motion once per new frame, never on repeated ticks.
        # Require two consistent differences on the same face. The raw deadband
        # always wins, and a forecast cannot cross the center or turn the axis.
        projected = list(error)
        slope = [0., 0.]
        if (self.source == source == "FACE" and .012 <= dt <= .100):
            for i, e in enumerate(error):
                delta = e - self.measurement[i]
                if not .004 <= abs(delta) <= .12:
                    continue
                v = slope[i] = delta/dt
                if abs(e) <= DEAD[i] or v*self.slope[i] <= 0 or e*v <= 0:
                    continue
                lead = self.horizon * .5 * (v+self.slope[i])
                cap = min(.045, .35*abs(e))
                projected[i] = clamp(e + clamp(lead, -cap, cap), -.5, .5)
        self.prediction_frames += int(tuple(projected) != tuple(error))
        self.expires = min(stamp+CAPTURE_TTL, now+FRESH_FOR)
        self.last_seen, self.key, self.source = stamp, target_id, source
        self.measurement, self.slope, self.error = tuple(error), slope, tuple(projected)

    def tick(self, now):
        if not math.isfinite(now):
            self.hold()
            return self.drive.command
        if self.last_tick is not None and not 0 < now-self.last_tick <= .080:
            self.drive.reset_filter()
        self.last_tick = now
        if self.key is not None and not self.last_seen <= now < self.expires:
            self.stale_stops += 1
            self.hold()
        return self.drive.step(now, self.key, self.error)


class MotorLoop:
    """Guard observations and actuator writes with the same short lock."""
    def __init__(self, servo, stopping):
        self.servo = servo
        self.stopping = stopping
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.thread = None
        self.fault = None
        self.low = list(servo.values)
        self.high = list(servo.values)
        self.peak = [0, 0]
        self.ticks = 0
        self.last_update = None
        self.max_interval = 0.
        self.started = None
        self.control = FollowControl()

    def start(self, initial):
        self.servo.start(initial)
        try:
            self.control = FollowControl(initial)
            self.low[:], self.high[:] = initial, initial
            self.started = time.monotonic()
            worker = threading.Thread(target=self._run, daemon=True)
            worker.start()
            self.thread = worker
        except BaseException:
            self.servo.close()
            raise

    def observe(self, key, error, ready, source, captured_at):
        with self.lock:
            self.control.observe(time.monotonic(), key, error, ready, source, captured_at)

    def position(self):
        with self.lock:
            return tuple(self.servo.values)

    def stats(self):
        with self.lock:
            elapsed = self.last_update-self.started if self.last_update is not None else 0.
            return dict(us=tuple(self.servo.values), low=tuple(self.low), high=tuple(self.high),
                        peak_step_us=tuple(self.peak), control_ticks=self.ticks,
                        control_t=round(self.last_update,4) if self.last_update is not None else None,
                        control_hz=round((self.ticks-1)/elapsed, 1) if elapsed > .25 else 0.,
                        max_interval_ms=round(1000*self.max_interval,1),
                        stale_stops=self.control.stale_stops,
                        prediction_frames=self.control.prediction_frames)

    def _run(self):
        deadline = time.monotonic()
        try:
            while not self.done.is_set() and not self.stopping():
                with self.lock:
                    if self.done.is_set() or self.stopping():
                        break
                    now = time.monotonic()
                    before = tuple(self.servo.values)
                    cmd = self.control.tick(now)
                    if before != cmd:
                        self.servo.write(cmd)
                    if self.last_update is not None:
                        self.max_interval = max(self.max_interval, now-self.last_update)
                    self.last_update = now
                    self.ticks += 1
                    for i,p in enumerate(self.servo.values):
                        self.peak[i] = max(self.peak[i], abs(p-before[i]))
                        self.low[i] = min(self.low[i], p)
                        self.high[i] = max(self.high[i], p)
                # Skip missed deadlines rather than issuing back-to-back writes.
                deadline = max(deadline + PERIOD, now + PERIOD*.5)
                self.done.wait(max(0., deadline-time.monotonic()))
        except Exception as exc:
            with self.lock:
                self.fault = str(exc) or type(exc).__name__
            print("PWM ERROR:", self.fault, flush=True)
        finally:
            # The camera thread may be blocked when a signal requests exit.
            with self.lock:
                self.servo.close()

    def close(self):
        self.done.set()
        if self.thread is not None:
            self.thread.join()
        self.servo.close()
