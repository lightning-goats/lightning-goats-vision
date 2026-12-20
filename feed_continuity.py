"""Private visual discontinuity experiment with a single sparse reference."""
from math import ceil, floor


class Continuity:
    def __init__(self, *, near_freeze=False):
        self.near_freeze = near_freeze
        self.previous = None
        self.detail = None
        self.covered = ()

    def observe(self, image, boxes=()):
        from PIL import Image, ImageChops, ImageStat
        sample = image.resize((64,36),Image.Resampling.NEAREST).convert("RGB")
        old, self.previous = self.previous, sample
        if self.near_freeze:
            previous_detail = self.detail
            self.detail = image.resize((160,90),Image.Resampling.BOX).convert("L").crop((0,10,160,80))
        # Keep checking covered regions even after the tracker drops the boxes.
        regions = set(self.covered)
        for x,y,r,b in boxes:
            area = (ceil(x*64/image.width),ceil(y*36/image.height),
                    floor(r*64/image.width),floor(b*36/image.height))
            if area[2]-area[0]>=3 and area[3]-area[1]>=3:
                regions.add(area)
        def blank(region):
            low,high = sample.crop(region).convert("L").getextrema()
            return high<=4 or low>=251
        self.covered = tuple(region for region in regions if blank(region))
        if self.covered:
            return "covered"
        if old is None:
            return None
        delta = ImageChops.difference(sample,old)
        if delta.getbbox() is None and (not self.near_freeze or self.detail.tobytes()==previous_detail.tobytes()):
            return "repeat"
        if self.near_freeze:
            # Exclude typical clock strips. Compare luminance before differencing
            # so tiny chroma shifts do not count as independent motion.
            motion = ImageChops.difference(sample.convert("L"),old.convert("L"))
            if sum(motion.crop((0,4,64,32)).histogram()[15:]) < 4:
                # Thin moving edges can fall between consecutive sparse sites.
                edges = ImageChops.difference(self.detail,previous_detail)
                if sum(edges.histogram()[15:]) < 4:
                    return "quiet"
        bins = delta.convert("L").histogram()
        if sum(bins[32:]) >= .35*sample.width*sample.height:
            # Allow only near-exact uniform exposure changes with preserved detail.
            shift = ImageStat.Stat(sample.convert("L")).median[0]-ImageStat.Stat(old.convert("L")).median[0]
            if 0 < abs(shift) <= 48:
                adjusted = old.point(lambda value:max(0,min(255,value+shift)))
                residual = ImageChops.difference(sample,adjusted)
                low,high = sample.convert("L").getextrema()
                outliers = sum(residual.convert("L").histogram()[13:])
                if high-low>=32 and outliers <= .01*sample.width*sample.height:
                    return None
            return "view"
        return None
