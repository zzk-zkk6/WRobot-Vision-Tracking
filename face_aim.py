"""Associate visible face positions with live body tracks. No identity features."""
import math
from tracking import HIGH, clamp


def face_error(face):
    x, y, w, h = face[:4]
    return x + w * .5 - .5, y + h * .5 - .5


def valid_face(f):
    return (len(f) == 5 and all(math.isfinite(a) for a in f)
            and .5 <= f[4] <= 1 and 0 < f[2] <= 1 and 0 < f[3] <= 1
            and 0 <= f[0] <= 1 - f[2] + 1e-6 and 0 <= f[1] <= 1 - f[3] + 1e-6)


def match_faces(people, faces):
    pairs = []
    for index, f in enumerate(faces):
        if not valid_face(f):
            continue
        fx, fy = f[0]+.5*f[2], f[1]+.5*f[3]
        for key, (x,y,w,h) in people.items():
            if w <= 0 or h <= 0:
                continue
            dx, rel_y = abs((fx-x)/w-.5), (fy-y)/h
            # A tight portrait cuts off the body, so the face can fill the box.
            cropped = y+h > .94
            if dx > .57 or rel_y < -.12 or rel_y > (.70 if cropped else .47):
                continue
            if f[2] > 1.28*w or f[3] > 1.15*h:
                continue
            expected = min(.52, .04 + .55*f[3]/h)
            cost = 1.6*dx + abs(rel_y - expected) + .24*(1-f[4])
            pairs.append((cost, index, key))
    matched, used = {}, set()
    for _,idx,key in sorted(pairs):
        if key not in matched and idx not in used:
            matched[key] = faces[idx]
            used.add(idx)
    return matched


def needs_second_pass(people, target, faces, matched):
    if not people:
        return not faces
    if target in people:
        return target not in matched
    return not matched


def can_skip_body(age, people, key, previous_face, fresh_faces):
    # Reuse just one body outline for a single intervening frame. Only the
    # current, unambiguous face measurement may drive the gimbal on that frame.
    if (not 0. <= age < .10 or len(people) != 1 or key not in people
            or key < 0 or previous_face is None):
        return False
    x,y = face_error(previous_face)
    near = [f for f in fresh_faces if valid_face(f) and
            (face_error(f)[0]-x)**2 + (face_error(f)[1]-y)**2 <= .085**2]
    return len(near) == 1 and match_faces(people, fresh_faces).get(key) == near[0]


def combine_faces(primary, extra):
    # Don't treat a second detector's view of the same face as a new person.
    result = list(primary)
    for f in extra:
        x, y = face_error(f)
        for idx, prev in enumerate(result):
            u, v = face_error(prev)
            if (abs(x-u) <= .32 * (f[2]+prev[2])
                    and abs(y-v) <= .32 * (f[3]+prev[3])):
                if f[4] > prev[4]:
                    result[idx] = f
                break
        else:
            result.append(f)
    return result


class FaceAim:
    def __init__(self):
        self.last_key = None
        self.last_face = None
        self.seen = -1e6
        self.standalone = 0

    def attach(self, now, people, faces, selector):
        # Keep a close-up face tracked even when the body detector loses it.
        matched = match_faces(people, faces)
        available = [f for f in faces if valid_face(f)]
        if not available:
            return matched
        recent = (selector.target is not None and selector.target == self.last_key
                  and self.last_face is not None and now-self.seen < .5)
        if recent:
            lx, ly = face_error(self.last_face)
            def dist(f):
                u,v = face_error(f)
                return (u-lx)**2 + (v-ly)**2
            near = min(available, key=dist)
            if dist(near) < .20**2 and self.last_key not in people:
                owner = next((k for k,v in matched.items() if v == near), None)
                if owner is not None and self.last_key < 0:
                    selector.target = owner
                elif not people:
                    people[self.last_key] = near[:4]
                    matched[self.last_key] = near
        if not people and (selector.target is None or now-selector.seen >= 1.):
            face = min(available, key=lambda f: sum(e*e for e in face_error(f)))
            self.standalone -= 1
            people[self.standalone] = face[:4]
            matched[self.standalone] = face
        return matched

    def aim(self, now, key, box, face, tilt):
        if key != self.last_key:
            self.last_key, self.last_face, self.seen = key, None, -1e6
        if face is not None:
            self.last_face, self.seen = face, now
            return face_error(face)
        x,y,w,h = box
        horizontal = x + .5*w - .5
        if now-self.seen < .6:
            # A blink or profile should not make the camera pitch down.
            return horizontal, 0.
        if y <= .035 and h >= .56:
            # Head above the image: gently lift while a person is still visible.
            # Stop short of the upper limit if no actual face is found.
            return horizontal, (-.11 if tilt < HIGH[1]-55 else 0.)
        # Estimate the upper body while turned away. Don't chase the waist.
        fraction = .25 if y+h >= .94 else .16
        return horizontal, clamp(y + h*fraction - .5, -.25, .25)
