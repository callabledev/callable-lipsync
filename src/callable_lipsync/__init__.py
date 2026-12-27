"""callable-lipsync: a tiny speech-to-face model. 16 kHz speech in, FLAME 2023 Open frames out at 25 fps.

    from callable_lipsync import LipSync
    model = LipSync("tiny")                # or "nano"
    for chunk in stream:                   # float32, 16 kHz mono, any chunk size
        frames = model(chunk)              # (n, 118): the frames this audio settled

A frame is 118 numbers: see LAYOUT. Rotations are axis-angle, in radians.
For a rig with ARKit blendshapes: Arkit("tiny")(frames) gives the 51 weights. For Google's GNM Head: Gnm()(frames).
"""
from pathlib import Path

import numpy as np

from .arkit import Arkit
from .engine import FRAME, Engine
from .gnm import Gnm

__version__ = "0.8.0"
__all__ = ["LipSync", "animate", "Arkit", "Gnm", "Engine", "LAYOUT", "MODELS", "AHEAD", "SAMPLE_RATE", "FPS"]

SAMPLE_RATE, FPS = 16000, 25
MODELS = ("tiny", "nano")
#: what the 118 numbers of a frame are
LAYOUT = {"expression": slice(0, 100), "chest": slice(100, 103), "jaw": slice(103, 106), "neck": slice(106, 109),
          "left_eye": slice(109, 112), "right_eye": slice(112, 115), "travel": slice(115, 118)}
#: seconds of audio ahead of a frame -> the engine's settings, and how many frames after a frame's own start it is ready
AHEAD = {0.64: dict(known=12, wait=4, ready=16), 0.48: dict(known=8, wait=4, ready=12), 0.32: dict(known=4, wait=4, ready=8),
         0.16: dict(known=0, wait=4, ready=5), 0.08: dict(known=-2, wait=2, ready=3), 0.0: dict(known=-4, wait=0, ready=1)}


def model_path(model="tiny"):
    """The folder with a model's files: inside the installed package, or the repository's models/ folder."""
    here = Path(__file__).resolve().parent
    for p in (here / "data" / model, here.parent.parent / "models" / model):
        if (p / "meta.json").exists():
            return p
    raise FileNotFoundError(f"callable-lipsync model {model!r} not found")


class LipSync:
    """A model on a stream of speech.

    model    "tiny" (lips, jaw, face, blinks, gaze, head, neck, upper body) or "nano" (lips, jaw, face, head)
    ahead    seconds of audio the model may hear before a frame is due: 0.64, 0.48, 0.32, 0.16, 0.08 or 0.
             More gives head motion that lands on the speech; the lips want 0.16. nano always uses 0.16.
    seed     tiny draws head, eye and blink motion: the same seed and audio give the same motion (None: a new one each reset)
    expressiveness   1 to 3: how strongly head and eyes react to the speech (tiny)
    threads  CPU threads for onnxruntime
    """

    def __init__(self, model="tiny", ahead=0.64, seed=None, expressiveness=2.0, threads=1, path=None):
        if path is None and model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        self.engine = Engine(path or model_path(model), threads=threads)
        self.nano = self.engine.nano
        self.reset(ahead=ahead, seed=seed, expressiveness=expressiveness)

    def reset(self, ahead=None, seed=None, expressiveness=None):
        """Start a new stream (a new utterance or a new speaker). Settings not given stay as they were."""
        if ahead is not None:
            ahead = 0.16 if self.nano else float(ahead)
            if ahead not in AHEAD:
                raise ValueError(f"ahead must be one of {sorted(AHEAD)}")
            self.ahead = ahead
        if expressiveness is not None:
            self.expressiveness = float(expressiveness)
        mode = AHEAD[self.ahead]
        #: a frame is ready this many frames (of 40 ms) after its own start
        self.delay_frames = mode["ready"]
        self.seed = int(np.random.SeedSequence().generate_state(1)[0] >> 1) if seed is None else int(seed)
        self.engine.reset(known=mode["known"], wait=mode["wait"], guide=self.expressiveness, seed=self.seed)
        self.samples = 0

    def __call__(self, audio):
        """Feed 16 kHz mono float audio (any length); returns the frames it settled, (n, 118), n may be 0."""
        audio = np.asarray(audio, np.float32).reshape(-1)
        self.samples += len(audio)
        self.engine.push(audio)
        return self.engine.step()

    def flush(self):
        """The frames still owed for the audio fed so far (the model waits for audio ahead; this feeds it silence)."""
        want = self.samples // FRAME - self.engine.out
        got = self(np.zeros((self.delay_frames + 12) * FRAME, np.float32)) if want > 0 else np.zeros((0, 118), np.float32)
        return got[:max(want, 0)]


def animate(audio, model="tiny", ahead=0.64, seed=0, expressiveness=2.0, threads=1):
    """A whole clip at once: 16 kHz mono float audio -> frames (len(audio) // 640, 118) at 25 fps."""
    m = LipSync(model, ahead=ahead, seed=seed, expressiveness=expressiveness, threads=threads)
    audio = np.asarray(audio, np.float32).reshape(-1)
    parts = [m(audio[i:i + 16000]) for i in range(0, len(audio), 16000)]
    return np.concatenate(parts + [m.flush()])
