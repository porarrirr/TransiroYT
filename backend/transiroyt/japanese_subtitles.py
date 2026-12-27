"""Japanese subtitle cues from translated lines, for SRT files and MP4 subtitle tracks."""
from __future__ import annotations

import re

from .caption_annotations import without_reaction_emojis
from .captions import Cue

# Two lines of 16 characters, the usual Japanese subtitle size. Translated
# lines are merged sentences: in the existing reports their median was 38
# characters and the 90th percentile 76, too long for one subtitle.
MAX_CHARACTERS = 32
# A one-word line ("Hit.", 0.3 s) is held long enough to read, up to the next line.
MIN_SECONDS = 1.0
_SENTENCE = re.compile(r"[^。！？!?]+[。！？!?]*[」』）)]*")
_CLAUSE = re.compile(r"[^、,]+[、,]*")


def subtitle_cues(lines: list[tuple[float, float, str]], duration: float) -> list[Cue]:
    """One cue per subtitle-sized part of each line, timed in proportion to its characters."""
    cues = []
    for start, end, text in lines:
        parts = _parts(without_reaction_emojis(text))
        total = sum(len(part) for part in parts)
        cursor = start
        for part in parts:
            following = cursor + (end - start) * len(part) / total
            cues.append(Cue(cursor, following, part))
            cursor = following
    # A delayed dub can run past the start of the next, undubbed line: each
    # cue then ends where the next one starts.
    cues.sort(key=lambda cue: cue.start)
    for cue, following in zip(cues, [*cues[1:], None], strict=True):
        limit = duration if following is None else following.start
        cue.end = min(max(cue.end, cue.start + MIN_SECONDS), limit)
    return [cue for cue in cues if cue.end > cue.start]


def _parts(text: str) -> list[str]:
    """Sentences, then clauses of a long sentence, joined back while they fit MAX_CHARACTERS."""
    pieces = []
    for sentence in (match.group().strip() for match in _SENTENCE.finditer(text)):
        if len(sentence) <= MAX_CHARACTERS:
            pieces.append(sentence)
        else:
            pieces += [match.group().strip() for match in _CLAUSE.finditer(sentence)]
    parts = []
    for piece in filter(None, pieces):
        if parts and len(parts[-1]) + len(piece) <= MAX_CHARACTERS:
            # Japanese joins without a space; "OK. Thanks." keeps its own.
            parts[-1] += (" " if parts[-1][-1].isascii() and piece[0].isascii() else "") + piece
        else:
            parts.append(piece)
    return parts
