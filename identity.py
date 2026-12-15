"""Conservative identity decisions for temporary tracker IDs."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Observation:
    track: int
    scores: dict[str, float]
    obstructed: bool = False


@dataclass
class TrackEvidence:
    candidate: str
    count: int
    displayed: bool = False


class IdentityGate:
    """Consume complete, ordered observations from a single tracker stream."""

    def __init__(self, names, observations_needed=3, enter=0.90, retain=0.80, margin=0.12):
        if observations_needed < 2 or not 0 <= retain <= enter <= 1 or not 0 < margin <= 1:
            raise ValueError("Invalid identity thresholds")
        self.names = frozenset(names)
        self.observations_needed = observations_needed
        self.enter = enter
        self.retain = retain
        self.margin = margin
        self.tracks = {}
        self.epoch = None
        self.tick = None

    def candidate(self, observation):
        if observation.obstructed or not observation.scores:
            return None
        scores = observation.scores
        if any(name not in self.names or not isinstance(score, (int, float)) or
               isinstance(score, bool) or not isfinite(score) or not 0 <= score <= 1
               for name, score in scores.items()):
            return None
        ranked = sorted(scores, key=scores.get, reverse=True)
        name = ranked[0]
        runner_up = scores[ranked[1]] if len(ranked) > 1 else 0
        previous = self.tracks.get(observation.track)
        threshold = self.retain if previous and previous.displayed and previous.candidate == name else self.enter
        if scores[name] >= threshold and scores[name] - runner_up >= self.margin:
            return name
        return None

    def update(self, epoch, tick, observations):
        if self.epoch == epoch and self.tick is not None and tick <= self.tick:
            return {}
        if self.epoch != epoch or self.tick is None or tick != self.tick + 1:
            self.tracks.clear()
        self.epoch, self.tick = epoch, tick
        tracks = Counter(observation.track for observation in observations)
        claimed = {observation.track: self.candidate(observation)
                   for observation in observations if tracks[observation.track] == 1}
        names = Counter(name for name in claimed.values() if name)
        next_tracks = {}
        displayed = {}
        for track, name in claimed.items():
            if name is None or names[name] != 1:
                continue
            previous = self.tracks.get(track)
            count = previous.count + 1 if previous and previous.candidate == name else 1
            visible = count >= self.observations_needed
            next_tracks[track] = TrackEvidence(name, min(count, self.observations_needed), visible)
            if visible:
                displayed[track] = name
        self.tracks = next_tracks
        return displayed
