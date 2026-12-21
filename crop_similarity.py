"""Check already reviewed crops for repeated views without assigning identity."""

from collections import defaultdict
from dataclasses import dataclass

from recognition import NAMES

MAX_DISTANCE = 7
MAX_ERROR = 15
MAX_RATIO = 1.15


@dataclass(frozen=True)
class Signature:
    pattern: int
    pixels: bytes
    aspect: float


def signature(image):
    from PIL import Image
    rgb = image.convert("RGB")
    gray = rgb.resize((9,8), Image.Resampling.BILINEAR).convert("L").tobytes()
    pattern = 0
    for y in range(8):
        for x in range(8):
            index = y*9+x
            pattern = (pattern << 1) | (gray[index] > gray[index+1])
    pixels = rgb.resize((16,16), Image.Resampling.BILINEAR).tobytes()
    return Signature(pattern, pixels, image.width/image.height)


class SimilarityAudit:
    """Any pair within seven bits must share at least one of eight bytes."""

    def __init__(self):
        self.index = defaultdict(list)
        self.entries = []
        self.counts = {"same_session":0, "other_session":0, "cross_split":0}
        self.examples = []
        self.repeated = {}
        self.comparisons = 0

    @staticmethod
    def _keys(current):
        return [(i, (current.pattern >> (8*i)) & 255) for i in range(8)]

    def seed(self, sample, current):
        """Index existing history without counting pairs internal to that history."""
        for key in self._keys(current):
            self.index[key].append(len(self.entries))
        self.entries.append((sample,current))

    def add(self, sample, current, checkpoint=None):
        keys = self._keys(current)
        candidates = set()
        for key in keys:
            candidates.update(self.index[key])
            self.index[key].append(len(self.entries))
        for index in sorted(candidates):
            self.comparisons += 1
            if checkpoint and self.comparisons % 4096 == 0:
                checkpoint()
            prior, old = self.entries[index]
            bits = (old.pattern ^ current.pattern).bit_count()
            if bits > MAX_DISTANCE or max(old.aspect,current.aspect) > MAX_RATIO*min(old.aspect,current.aspect):
                continue
            limit = MAX_ERROR * len(old.pixels)
            total = 0
            for a,b in zip(old.pixels,current.pixels,strict=True):
                total += abs(a-b)
                if total > limit:
                    break
            if total > limit:
                continue
            category = ("cross_split" if sample["split"] != prior["split"] else
                        "same_session" if sample["session"] == prior["session"] else "other_session")
            self.counts[category] += 1
            # Only thin direct matches against retained observations on a reviewed training track.
            if (category == "same_session" and sample["split"] == "train"
                    and sample.get("track") and sample["track"] == prior.get("track")
                    and sample.get("label") in NAMES and sample["label"] == prior.get("label")
                    and prior["id"] not in self.repeated):
                self.repeated.setdefault(sample["id"],prior["id"])
            if self.counts[category] <= 16:
                self.examples.append({"category":category, "ids":[prior["id"],sample["id"]],
                                      "bits":bits, "mean_error":round(total/len(old.pixels),2)})
        self.entries.append((sample,current))

    def report(self):
        n = len(self.entries)
        return {"algorithm":"dhash64-rgb16-v1", "max_bits":MAX_DISTANCE,
                "max_mean_error":MAX_ERROR, "max_aspect_ratio":MAX_RATIO,
                "samples":n, "possible_pairs":n*(n-1)//2, "candidate_pairs":self.comparisons,
                "repeated_training":dict(self.repeated), "counts":dict(self.counts), "examples":list(self.examples)}
