"""Frame-rate independent two-axis follower. No Maix imports in the control law."""
import math

CENTER = 1500                  # command units are microseconds, not degrees
LOW = (600, 1355)              # pan, tilt in us
HIGH = (2400, 1830)            # extra clearance only in the upward direction
MAX_GAP = 0.35
DEAD = (0.040, 0.052)          # fractions of full image width / height
GAIN = (2580.0, 1490.0)        # us/s per full-frame error
MAX_RATE = (450.0, 240.0)      # us/s
ACCEL = (3550.0, 1820.0)       # us/s²
BRAKE = (420.0, 700.0)         # taper toward the stop in the requested direction
MAX_STEP = 16.0                # allow for integer rounding and 1 us suppressed writes
# Measured from this camera: raising A19 moves the scene right, A18 down.
DIRECTION = (-1, -1)


def clamp(x, lo, hi):
    return min(hi, max(lo, x))


def allowed(i, pulse):
    return type(pulse) is int and LOW[i] <= pulse <= HIGH[i]


def limited_by_travel(pulses, errors):
    # If the target has returned, it can be followed even at a travel limit.
    if errors is None:
        return False
    return any((pulses[i] <= LOW[i]+1 or pulses[i] >= HIGH[i]-1)
               and abs(errors[i]) > DEAD[i]
               and (pulses[i] - CENTER) * DIRECTION[i] * errors[i] > 0
               for i in range(2))


class Selector:
    """Prefer the current live track. Do not follow predictions while it is absent."""
    def __init__(self):
        self.target = None
        self.seen = -1e9

    def choose(self, now, active, visible_faces=None):
        if self.target is not None and self.target not in active:
            if now - self.seen < 1.0:
                return None
            self.target = None
        if self.target is None and active:
            def distance(key):
                x, y, w, h = active[key]
                return (x + w * .5 - .5)**2 + (y + h * .5 - .5)**2
            candidates = [k for k in active if visible_faces and k in visible_faces]
            self.target = min(candidates or active, key=distance)
        if self.target is not None:
            self.seen = now
        return self.target

    def pick(self, now, active, u, v):
        hits = [k for k,(x,y,w,h) in active.items() if x <= u <= x+w and y <= v <= y+h]
        if hits:
            self.target = min(hits, key=lambda k: active[k][2] * active[k][3])
            self.seen = now


class Follower:
    def __init__(self):
        self.pos = [float(CENTER), float(CENTER)]
        self.last = None
        self.reset_filter()

    def reset_filter(self):
        self.target = None
        self.smooth = [0., 0.]
        self.speed = [0., 0.]
        self.moving = [False, False]

    @property
    def command(self):
        return tuple(round(p) for p in self.pos)

    def step(self, now, target_id, error_or_None, paused=False):
        dt = 0 if self.last is None else now - self.last
        self.last = now
        e = error_or_None
        if (paused or target_id is None or e is None or len(e) != 2 or dt <= 0 or dt > MAX_GAP
                or not all(math.isfinite(v) and abs(v) <= .51 for v in e)):
            self.reset_filter()
            return self.command
        if self.target != target_id:
            self.reset_filter()
            self.target = target_id
            self.smooth[:] = e
            return self.command

        dt = min(.085, dt)       # never integrate across a stalled or slow frame
        alpha = 1.0 - math.exp(-dt / .035)
        for i in range(2):
            if e[i] * self.smooth[i] < 0:
                # A confirmed crossing cancels momentum from the other side.
                self.smooth[i] = e[i]
                self.speed[i] = 0.
                self.moving[i] = False
            self.smooth[i] += alpha * (e[i] - self.smooth[i])
            m = self.smooth[i]
            threshold = DEAD[i] * (0.68 if self.moving[i] else 1.0)
            if abs(m) <= threshold or abs(e[i]) <= threshold:
                if abs(e[i]) <= threshold:
                    self.smooth[i] = e[i]
                self.moving[i] = False
                self.speed[i] = 0.
                continue
            self.moving[i] = True
            rate = GAIN[i] * (min(abs(m),abs(e[i])) - DEAD[i]*.55)
            direction = DIRECTION[i] * math.copysign(1., m)
            remaining = HIGH[i]-self.pos[i] if direction > 0 else self.pos[i]-LOW[i]
            edge_rate = max(25., math.sqrt(2. * BRAKE[i] * remaining))
            goal = direction * min(rate, MAX_RATE[i], edge_rate)
            if goal * self.speed[i] < 0:
                self.speed[i] = 0.
            dv = ACCEL[i] * dt
            self.speed[i] += clamp(goal - self.speed[i], -dv, dv)
            if abs(e[i]) < 2*DEAD[i]:
                self.speed[i] = clamp(self.speed[i], -rate, rate)
            delta = clamp(dt * self.speed[i], -MAX_STEP, MAX_STEP)
            nxt = self.pos[i] + delta
            self.pos[i] = clamp(nxt, LOW[i], HIGH[i])
            if self.pos[i] != nxt:
                self.speed[i] = 0.
        return self.command
