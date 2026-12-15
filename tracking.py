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


@dataclass(frozen=True)
class Match:
    track: int
    obstructed: bool


@dataclass
class Track:
    box: tuple
    tick: int
    velocity: tuple
    appearance: tuple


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


class Tracker:
    def __init__(self, method="motion"):
        if method not in ("overlap", "motion", "appearance"):
            raise ValueError("Unknown tracker")
        self.method = method
        self.tracks = {}
        self.next_id = 1
        self.epoch = None
        self.tick = None

    def allocate(self):
        track = self.next_id
        self.next_id += 1
        return track

    def step(self, epoch, tick, observations):
        if self.epoch != epoch or self.tick is None or tick != self.tick + 1:
            self.tracks.clear()
        self.epoch, self.tick = epoch, tick
        if len(observations) > MAX_ANIMALS:
            self.tracks.clear()
            return [Match(self.allocate(), True) for _ in observations]
        for item in observations:
            a,b,c,d = item.box
            if (not all(isfinite(n) for n in item.box) or a >= c or b >= d
                    or any(not 0 <= n <= 1 for n in item.appearance)):
                self.tracks.clear()
                raise ValueError("Invalid detection")
        active = {key: track for key,track in self.tracks.items() if tick-track.tick <= 3}
        ids = list(active)
        blocked = [any(i != j and iou(item.box, other.box) >= .10
                       for j,other in enumerate(observations))
                   for i,item in enumerate(observations)]
        costs = [[cost(active[key], item, tick, self.method, blocked[i]) for key in ids]
                 for i,item in enumerate(observations)]
        matches = []
        for index, column in enumerate(assignment(costs)):
            item = observations[index]
            track_id = ids[column] if column is not None else self.allocate()
            old = active.get(track_id)
            close = sorted(x for x in costs[index] if x < 1.)
            uncertain = blocked[index] or (len(close) >= 2 and close[1]-close[0] < .10)
            if old and column is not None and costs[index][column] > close[0]:
                uncertain = True
            velocity = (0., 0.)
            if old:
                a,b = center(old.box)
                x,y = center(item.box)
                gap = tick-old.tick
                velocity = ((x-a)/gap, (y-b)/gap)
            # Never replace motion or appearance with a merged observation.
            if not (uncertain and old):
                active[track_id] = Track(item.box, tick, velocity, () if uncertain else item.appearance)
            matches.append(Match(track_id, uncertain))
        assigned = {match.track for match in matches}
        ranked = sorted(active, key=lambda key: (key in assigned, active[key].tick), reverse=True)
        self.tracks = {key: active[key] for key in ranked[:MAX_ANIMALS]}
        return matches
