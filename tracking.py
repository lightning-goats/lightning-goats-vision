"""Bounded assignment of anonymous detections. Identity scores never participate in matching."""

from dataclasses import dataclass
from functools import lru_cache
from math import hypot, isfinite

from regions import iou


MAX_ANIMALS = 8


@dataclass(frozen=True)
class Detection:
    box: tuple
    appearance: tuple = ()
    composite: bool = False


@dataclass(frozen=True)
class Match:
    track: int
    obstructed: bool
    contested: bool = False
    new_track: bool = False


@dataclass
class Track:
    box: tuple
    tick: int
    velocity: tuple
    appearance: tuple
    clean: bool = True


def center(box):
    x1, y1, x2, y2 = box
    return (x1+x2)/2, (y1+y2)/2


def appearance(image, box):
    """Compute a small color descriptor without using an identity prediction."""
    x1, y1, x2, y2 = box
    dx, dy = (x2-x1)//5, (y2-y1)//5
    crop = image.crop((x1+dx, y1+dy, x2-dx, y2-dy))
    return tuple(x/255 for x in crop.convert("RGB").resize((3, 3)).tobytes())


def assignment(costs, missing=1.0):
    """Find a minimum total cost across one-to-one assignments, with an unmatched option."""
    if len(costs) > MAX_ANIMALS or any(len(row) > MAX_ANIMALS for row in costs):
        raise ValueError("Assignment exceeds tracking budget")

    @lru_cache(None)
    def solve(row, used):
        if row == len(costs):
            return 0., ()
        tail, columns = solve(row+1, used)
        best = missing + tail, (None,) + columns
        for column, value in enumerate(costs[row]):
            if used & (1 << column) or value >= missing:
                continue
            tail, columns = solve(row+1, used | (1 << column))
            if value + tail < best[0]:
                best = value + tail, (column,) + columns
        return best
    return solve(0, 0)[1]


def contested(costs, columns, margin):
    """Find near ties between a matched detection and an unmatched arrival."""
    held = set()
    arrivals = [i for i, column in enumerate(columns) if column is None]
    for i,column in enumerate(columns):
        if column is None:
            continue
        for j in arrivals:
            alternate = costs[j][column]
            if alternate < 1 and alternate - costs[i][column] < margin:
                held.update((i,j))
    return held


def cost(track, observation, tick, method, obscured):
    if method == "overlap":
        return 1-iou(track.box, observation.box) if tick-track.tick == 1 else 1.
    x, y = center(track.box)
    u, v = center(observation.box)
    dx, dy = track.velocity
    gap = tick - track.tick
    x1, y1, x2, y2 = track.box
    scale = max(x2-x1, y2-y1)
    distance = hypot(x+dx*gap-u, y+dy*gap-v) / scale
    if distance > .8 + .15*(gap-1):
        return 1.
    value = distance + .05*(gap-1)
    if method == "appearance" and not obscured and track.appearance and observation.appearance:
        if len(track.appearance) != len(observation.appearance):
            return 1.
        difference = sum(abs(a-b) for a,b in zip(track.appearance, observation.appearance))
        value += 1.5 * difference / len(track.appearance)
    return value


def area(box):
    a,b,c,d = box
    return (c-a)*(d-b)


def overlapping(boxes):
    """Indices blocked by a neighboring box before motion association."""
    return {i for i,box in enumerate(boxes)
            if any(i!=j and iou(box,other)>=.10 for j,other in enumerate(boxes))}


def covers(box,other,fraction=.60):
    a,b,c,d = box
    x,y,r,s = other
    overlap = max(0,min(c,r)-max(a,x))*max(0,min(d,s)-max(b,y))
    return overlap >= fraction*area(other)


def spans_pair(box, previous):
    """One detection covers most of two distinct boxes seen together."""
    inside = []
    for other in previous:
        if covers(box,other):
            if any(iou(other, neighbor) < .50 for neighbor in inside):
                return True
            inside.append(other)
    return False


class Tracker:
    def __init__(self, method="motion", *, guard_merges=True, arrival_margin=0.0,
                 reset_arrival_velocity=False):
        if method not in ("overlap", "motion", "appearance"):
            raise ValueError("Unknown tracker")
        self.guard_merges = guard_merges
        if not 0 <= arrival_margin <= 1:
            raise ValueError("Invalid arrival margin")
        self.arrival_margin = arrival_margin
        self.reset_arrival_velocity = reset_arrival_velocity
        self.previous_boxes = ()
        self.close_pairs = []
        self.merges = []
        self.last_boxes_tick = None
        self.method = method
        self.tracks = {}
        self.next_id = 1
        self.epoch = None
        self.tick = None

    def allocate(self):
        track = self.next_id
        self.next_id += 1
        return track

    def reset(self):
        self.tracks.clear()
        self.previous_boxes = ()
        self.close_pairs = []
        self.merges = []
        self.last_boxes_tick = None

    def merged(self, tick, observations, blocked):
        boxes = [item.box for item in observations]
        if not self.guard_merges or not boxes:
            return [False]*len(boxes)
        if self.last_boxes_tick is None or tick-self.last_boxes_tick > 3:
            self.previous_boxes = ()
            self.close_pairs = []
            self.merges = []
        flags = []
        retained = []
        previous = [(old,floor,stamp) for old,floor,stamp in self.merges
                    if tick-stamp <= 3 and not spans_pair(old,boxes)]
        for index, box in enumerate(boxes):
            # Keep the original size floor through long merges. A moving composite
            # must not become a new clean track when the old tracks expire.
            minimum = next((floor for old,floor,_ in previous
                            if iou(box,old) >= .50 and area(box) >= floor), None)
            # Two overlapping but still separate detections already trigger the
            # ordinary obstruction rule. Never latch both sides of a crossing.
            close = any(covers(box,a,.50) and covers(box,b,.50) for a,b in self.close_pairs)
            if minimum is None and (observations[index].composite or
                                    (not blocked[index] and (spans_pair(box,self.previous_boxes) or close))):
                minimum = .75*area(box)
            flags.append(minimum is not None)
            if minimum is not None:
                retained.append((box,minimum,tick))
        # A brief missing detection can coincide with unrelated visible animals.
        retained.extend(entry for entry in previous
                        if not any(iou(entry[0],box) >= .50 for box in boxes))
        self.previous_boxes = boxes
        self.last_boxes_tick = tick
        self.merges = retained[:MAX_ANIMALS]
        return flags

    def step(self, epoch, tick, observations):
        if self.epoch != epoch or self.tick is None or tick != self.tick + 1:
            self.reset()
        self.epoch, self.tick = epoch, tick
        if len(observations) > MAX_ANIMALS:
            self.reset()
            return [Match(self.allocate(), True, new_track=True) for _ in observations]
        for item in observations:
            a,b,c,d = item.box
            if (not all(isfinite(n) for n in item.box) or a >= c or b >= d
                    or any(not 0 <= n <= 1 for n in item.appearance)):
                self.reset()
                raise ValueError("Invalid detection")
        active = {key: track for key,track in self.tracks.items() if tick-track.tick <= 3}
        ids = list(active)
        neighbors = overlapping([item.box for item in observations])
        blocked = [i in neighbors for i in range(len(observations))]
        merged = self.merged(tick, observations, blocked)
        costs = [[1. if merged[i] else cost(active[key], item, tick, self.method, blocked[i]) for key in ids]
                 for i,item in enumerate(observations)]
        matches = []
        columns = assignment(costs)
        held = contested(costs, columns, self.arrival_margin) if self.arrival_margin else set()
        for index, column in enumerate(columns):
            if merged[index]:
                matches.append(Match(self.allocate(), True, new_track=True))
                continue
            item = observations[index]
            track_id = ids[column] if column is not None else self.allocate()
            old = active.get(track_id)
            close = sorted(x for x in costs[index] if x < 1.)
            uncertain = blocked[index] or (len(close) >= 2 and close[1]-close[0] < .10)
            if old and column is not None and costs[index][column] > close[0]:
                uncertain = True
            velocity = (0., 0.)
            # Displacement at a competing arrival may be a change of animal.
            # Optionally wait for a second position before extrapolating.
            if old and not (self.reset_arrival_velocity and index in held):
                a,b = center(old.box)
                x,y = center(item.box)
                gap = tick-old.tick
                velocity = ((x-a)/gap, (y-b)/gap)
            # Never replace motion or appearance with a merged observation.
            if not (uncertain and old):
                active[track_id] = Track(item.box, tick, velocity, () if uncertain else item.appearance,
                                         clean=not uncertain)
            # The warning never changes the current assignment.
            matches.append(Match(track_id, uncertain or index in held, contested=index in held,
                                 new_track=column is None))
        if observations and self.guard_merges:
            # An overlap on entry can precede a collapsed pair even when
            # neither track has a clean history. Ignore near-duplicate boxes
            # unless supported by earlier evidence of two distinct animals.
            prior = self.close_pairs
            self.close_pairs = []
            for i,m in enumerate(matches):
                a = active.get(m.track)
                if not blocked[i] or not a:
                    continue
                for j in range(i):
                    b = active.get(matches[j].track)
                    x,y = observations[i].box,observations[j].box
                    overlap = iou(x,y)
                    if not b or overlap<.10:
                        continue
                    distinct = a.clean and b.clean and a.tick==b.tick and iou(a.box,b.box)<.10
                    # Continue the warning geometrically when old track IDs expire.
                    # Never carry a name, clean feature or track ID through this path.
                    if overlap<=.80 or distinct or any((iou(x,u)>=.50 and iou(y,v)>=.50) or
                                       (iou(x,v)>=.50 and iou(y,u)>=.50) for u,v in prior):
                        self.close_pairs.append((x,y))
        assigned = {match.track for match in matches}
        ranked = sorted(active, key=lambda key: (key in assigned, active[key].tick), reverse=True)
        self.tracks = {key: active[key] for key in ranked[:MAX_ANIMALS]}
        return matches
