from dataclasses import dataclass
from unittest import TestCase
from unittest.mock import Mock
from PIL import Image

from recording_probe import edge_boxes


@dataclass(frozen=True)
class Proposal:
    box: tuple
    score: float=.6


class LeftClip(TestCase):
    def test_only_original_edges_allowed(self):
        detector=Mock()
        detector.detect.return_value=[Proposal(b) for b in [
            (0,340,200,640),(5,2,160,80),(240,70,638,300),(3,3,637,330)]]
        image=Image.new("RGB",(1280,720))
        image.putpixel((0,80),(5,7,11))
        items,n=edge_boxes(detector,image)
        tile=detector.detect.call_args.args[0]
        self.assertEqual(tile.size,(640,640))
        self.assertEqual(tile.getpixel((0,0)),(5,7,11))
        self.assertEqual(n,2)
        self.assertEqual(items,[Proposal((0,420,200,720)),Proposal((3,83,637,410))])
        with self.assertRaises(ValueError):
            edge_boxes(detector,tile)
