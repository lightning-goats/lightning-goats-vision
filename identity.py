"""Conservative identity decisions for temporary tracker IDs."""

from collections import Counter
from dataclasses import dataclass
from math import isfinite

from regions import iou


@dataclass(frozen=True)
class Observation:
    track: int
    scores: dict[str, float]
    obstructed: bool = False
    contested: bool = False
    box: tuple | None = None
    new_track: bool = False

    @classmethod
    def from_match(cls, match, scores, box=None):
        return cls(match.track, scores, match.obstructed, match.contested, box, match.new_track)


@dataclass
class TrackEvidence:
    candidate: str
    count: int
    displayed: bool = False
    last_displayed: str | None = None


class IdentityGate:
    """Consume complete, ordered observations from a single tracker stream."""

    def __init__(self, names, observations_needed=3, enter=0.90, retain=0.80, margin=0.12,
                 *, switch_needed=None, conservative_claims=True, arrival_needed=None,
                 replacement_iou=None, recovery_needed=None):
        if switch_needed is None:
            switch_needed = 2 * observations_needed
        if arrival_needed is None:
            arrival_needed = observations_needed
        if (type(observations_needed) is not int or observations_needed < 2
                or type(arrival_needed) is not int or arrival_needed < observations_needed
                or type(switch_needed) is not int or switch_needed < observations_needed
                or not 0 <= retain <= enter <= 1 or not 0 < margin <= 1):
            raise ValueError("Invalid identity thresholds")
        if replacement_iou is not None and not 0 < replacement_iou <= 1:
            raise ValueError("Invalid replacement overlap")
        if recovery_needed is not None and (type(recovery_needed) is not int or recovery_needed<observations_needed):
            raise ValueError("Invalid recovery threshold")
        self.recovery_needed = recovery_needed or observations_needed
        self.recoveries = {}
        self.replacement_iou = replacement_iou
        self.names = frozenset(names)
        self.observations_needed = observations_needed
        self.switch_needed = switch_needed
        self.arrival_needed = arrival_needed
        # Only remember recency of risk, never a pre-contest name or score.
        self.contests = {}
        self.conservative_claims = conservative_claims
        self.enter = enter
        self.retain = retain
        self.margin = margin
        self.tracks = {}
        self.epoch = None
        self.tick = None

    def candidate(self, observation, *, claim=False):
        if observation.obstructed or observation.contested or not observation.scores:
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
        retaining = previous and previous.displayed and previous.candidate == name
        threshold = self.retain if claim or retaining else self.enter
        if scores[name] >= threshold and scores[name] - runner_up >= self.margin:
            return name
        return None

    def update(self, epoch, tick, observations):
        if self.epoch == epoch and self.tick is not None and tick <= self.tick:
            return {}
        if self.epoch != epoch or self.tick is None or tick != self.tick + 1:
            self.tracks.clear()
            self.contests.clear()
            self.recoveries.clear()
        self.epoch, self.tick = epoch, tick
        observations = list(observations)
        for o in observations:
            if o.new_track:
                self.tracks.pop(o.track,None)
                self.recoveries.pop(o.track,None)
                self.contests.pop(o.track,None)
        if self.arrival_needed > self.observations_needed:
            # Match the anonymous tracker's three-tick lifetime through brief loss.
            self.contests = {k:v for k,v in self.contests.items() if tick-v[0] <= 3}
            visible_ids = {o.track for o in observations}
            # Only absent tracks can pass on a warning. Freeze their boxes
            # before updating so the result is independent of input order.
            lost = [box for k,(_,box) in self.contests.items()
                    if k not in visible_ids and box is not None]
            for o in observations:
                replacement = (self.replacement_iou is not None and o.new_track
                               and o.box is not None and any(
                                   iou(o.box,b) >= self.replacement_iou for b in lost))
                if o.contested or o.track in self.contests or replacement:
                    self.contests[o.track] = tick, o.box
        tracks = Counter(observation.track for observation in observations)
        claimed = {observation.track: self.candidate(observation)
                   for observation in observations if tracks[observation.track] == 1}
        # A credible second claimant can veto display even below the entry threshold.
        # Veto evidence never counts toward acquiring a name.
        names = (Counter(self.candidate(o,claim=True) for o in observations)
                 if self.conservative_claims else Counter(claimed.values()))
        if self.recovery_needed > self.observations_needed:
            # Only a risk timestamp survives, never an identity or a vote.
            self.recoveries = {k:t for k,t in self.recoveries.items() if tick-t<=3}
            for track,prior in self.tracks.items():
                name = claimed.get(track)
                if prior.last_displayed and (name is None or names[name]!=1):
                    self.recoveries[track] = tick-1
            for track in tracks.keys() & self.recoveries.keys():
                self.recoveries[track] = tick
        next_tracks = {}
        displayed = {}
        for track, name in claimed.items():
            if name is None or names[name] != 1:
                continue
            previous = self.tracks.get(track)
            count = previous.count + 1 if previous and previous.candidate == name else 1
            last = previous.last_displayed if previous else None
            needed = self.switch_needed if last and name != last else self.observations_needed
            if track in self.contests:
                needed = max(needed, self.arrival_needed)
            if track in self.recoveries:
                needed = max(needed,self.recovery_needed)
            visible = count >= needed
            next_tracks[track] = TrackEvidence(name, min(count, needed), visible, name if visible else last)
            if visible:
                self.contests.pop(track, None)
                self.recoveries.pop(track,None)
                displayed[track] = name
        self.tracks = next_tracks
        return displayed


class EdgeGate(IdentityGate):
    """Private replay option. Border observations can veto a name but never earn it."""

    def __init__(self, names, size, *, edge_px=2, **kwargs):
        super().__init__(names, **kwargs)
        self.baseline=IdentityGate(self.names, **kwargs)
        if (not self.conservative_claims or type(edge_px) is not int or edge_px < 0
                or not isinstance(size,(tuple,list)) or len(size)!=2
                or any(type(n) is not int or n<=2*edge_px+1 for n in size)):
            raise ValueError("Expected frame dimensions and conservative conflict checks")
        self.size=tuple(size)
        self.edge_px=edge_px

    def candidate(self, observation, *, claim=False):
        if not claim:
            box=observation.box
            if (not isinstance(box,(tuple,list)) or len(box)!=4 or
                    not all(type(v) in (int,float) and isfinite(v) for v in box)):
                return None
            x,y,r,b=box
            w,h=self.size
            if x>=r or y>=b or min(x,y,w-r,h-b)<=self.edge_px:
                return None
        return super().candidate(observation,claim=claim)

    def update(self, epoch, tick, observations):
        # Clearing an edge vote can also erase the longer switch requirement.
        # Keep the unmodified decision as a veto only, never as a source of votes.
        observations=list(observations)
        allowed=self.baseline.update(epoch,tick,observations)
        clear=super().update(epoch,tick,observations)
        return {k:v for k,v in clear.items() if allowed.get(k)==v}
