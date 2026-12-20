"""Compare timestamp overlays and JPEG perturbations on one indexed training sequence."""
from io import BytesIO
from PIL import Image, ImageDraw

from continuity_replay import training_images, trial


def perturb(images, start, freeze, jpeg):
    for i,source in enumerate(images):
        if freeze and start<=i<start+5:
            source = images[start-1]
        image = source.copy()
        draw = ImageDraw.Draw(image)
        draw.rectangle((0,0,240,58),fill="black")
        draw.text((5,4),f"12:00:{i//5:02}.{i%5*2}",fill="white",font_size=36)
        if jpeg:
            data = BytesIO()
            image.save(data,format="JPEG",quality=(72,85,93)[i%3])
            with Image.open(data) as decoded:
                image = decoded.convert("RGB")
        yield image


def measure(images):
    for jpeg in (False, True):
        for start in (None,4,7,10):
            if start and start+5>len(images):
                continue
            frames = list(perturb(images,start,start is not None,jpeg))
            for strict in (False,True):
                rows = trial(frames,near_freeze=strict)
                fault = range(start,start+5) if start else ()
                stale = sum(rows[i]["named"] for i in fault)
                withheld = [i for i,row in enumerate(rows) if row["interruption"] and i not in fault]
                print("jpeg",jpeg,"start",start,"strict",strict,"stale",stale,
                      "other resets",withheld,"named",sum(row["named"] for row in rows))
            del frames


if __name__=="__main__":
    measure(training_images())


def display_cases(speed=10):
    """Use synthetic animation in the file-only browser harness. No media leaves Python."""
    images = []
    for i in range(18):
        step = 8 if 9<=i<14 else i
        image = Image.new("RGB",(640,360),"grey")
        image.paste("white",(140+step*speed,160,200+step*speed,230))
        image.paste("white",(0,0,20*i+10,30))
        images.append(image)
    cases = []
    for strict in (False,True):
        rows = trial(images,near_freeze=strict)
        frames = []
        epoch = 0
        for i,row in enumerate(rows):
            if row["interruption"]:
                epoch += 1
            target = dict(name="Nova",box=[120/640,130/360,290/640,340/360])
            tags = [dict(id=str(track),**target) for track in row["ids"]]
            frames.append(dict(ms=i*200,epoch=epoch,tags=tags,
                               animals=[] if 9<=i<14 else [target]))
        cases.append(dict(encounter="strict" if strict else "original",frames=frames))
    return cases
