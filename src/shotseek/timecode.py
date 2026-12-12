"""Frame numbers to SMPTE timecode (HH:MM:SS:FF).

Frame rates are exact fractions (29.97 fps is 30000/1001), so times never drift.

Non-drop-frame (default) counts frames at the nominal integer rate: at 29.97
fps a frame label of 00:01:00:00 is 1800 frames, slightly more than 60 real
seconds. Drop-frame (29.97 and 59.94 only, separator ';') skips frame labels
2 (or 4) at the start of every minute except every tenth minute, which keeps
labels within a frame of real time. Frames themselves are never dropped.
"""

from fractions import Fraction

DROP_FRAME_RATES = {Fraction(30000, 1001): 2, Fraction(60000, 1001): 4}


def seconds(frame: int, fps: Fraction) -> float:
    """Exact time of a frame, in seconds."""
    return float(frame / fps)


def timecode(frame: int, fps: Fraction, drop_frame: bool = False) -> str:
    """Timecode of a frame number (counting from 0)."""
    if frame < 0:
        raise ValueError("frame must be >= 0")
    nominal = round(fps)
    separator = ":"
    if drop_frame:
        if fps not in DROP_FRAME_RATES:
            raise ValueError(
                f"drop-frame timecode only exists for 29.97 and 59.94 fps, not {float(fps):g}"
            )
        drop = DROP_FRAME_RATES[fps]
        per_10_min = nominal * 600 - drop * 9  # labels skipped in 9 of every 10 minutes
        per_min = nominal * 60 - drop
        tens, rest = divmod(frame, per_10_min)
        frame += drop * 9 * tens
        if rest > drop:
            frame += drop * ((rest - drop) // per_min)
        separator = ";"
    ff = frame % nominal
    total_s = frame // nominal
    hh, rem = divmod(total_s, 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh:02d}:{mm:02d}:{ss:02d}{separator}{ff:02d}"
