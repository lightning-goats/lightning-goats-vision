"""Bounded reconnect for private measurement. Each attempt requires a fresh baseline."""

import time

from profile_trial import StopTrial
from vision_control import OverlayGate

DELAYS = (5, 15)
TRANSIENT = {"Video ended", "No fresh frame", "No video after startup",
             "TimeoutError", "ConnectionResetError", "EOFError"}


def attempts(run, retries, *, sleep=time.sleep, heartbeat=None):
    if type(retries) is not int or not 0 <= retries <= len(DELAYS):
        raise ValueError("Unsupported retry limit")
    gate = OverlayGate()
    for index in range(retries+1):
        if not gate.allows_output():
            raise StopTrial("Disabled or control changed")
        report = run(index)
        if (report["status"] not in TRANSIENT or not report.get("reader_stopped") or
                report.get("camera_failure") != report["status"] or index == retries):
            return report
        # Never reuse an old buffer, detector, OBS window, or anonymous track ID namespace.
        for tick in range(DELAYS[index]*4):
            if not gate.allows_output():
                raise StopTrial("Disabled or control changed")
            if heartbeat and tick % 8 == 0:
                heartbeat()
            sleep(.25)
