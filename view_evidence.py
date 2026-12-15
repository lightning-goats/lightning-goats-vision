"""Replay saved detector views before cross-view suppression. Geometry only."""

from typing import NamedTuple

from regions import suppress, views
from tracking import spans_pair


class Candidate(NamedTuple):
    box: tuple
    score: float
    origin: int


def replay(report, size):
    """Return full-view predictions and indices of warned final boxes, or reject incomplete logs."""
    saved = report.get("views")
    if not isinstance(saved,list) or len(saved)!=5 or report.get("threshold")!=.40:
        return None
    by_view = []
    for index,(view,region) in enumerate(zip(saved,views(*size,tiled=True),strict=True)):
        if (not isinstance(view,dict) or view.get("truncated") is not False
                or view.get("region") != list(region)):
            return None
        predictions = view.get("predictions")
        if not isinstance(predictions,list) or len(predictions)>8:
            return None
        items = []
        for p in predictions:
            if not isinstance(p,dict):
                return None
            box,score = p.get("box"),p.get("score")
            if (not isinstance(box,list) or len(box)!=4 or any(type(n) is not int for n in box)
                    or not region[0]<=box[0]<box[2]<=region[2]
                    or not region[1]<=box[1]<box[3]<=region[3]
                    or type(score) not in (int,float) or not .30<=score<=1):
                return None
            if score>=.40:
                items.append(Candidate(tuple(box),score,index))
        by_view.append(items)
    final = suppress([p for group in by_view for p in group])
    def export(items):
        return [dict(box=list(p.box),score=round(p.score,5)) for p in items]
    if export(final)!=report.get("detections"):
        return None
    # Suppress within each independent view before looking for distinct animals.
    separate = [suppress(group) for group in by_view]
    warnings = {i for i,p in enumerate(final)
                if any(j!=p.origin and spans_pair(p.box,[q.box for q in group])
                       for j,group in enumerate(separate))}
    return export(separate[0]),warnings
