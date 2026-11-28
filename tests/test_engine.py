import numpy as np
import pytest

from callable_lipsync import AHEAD, LAYOUT, Arkit, LipSync, animate


def speech_like(seconds=3.0, seed=0):
    """Bursts of filtered noise with pauses: not speech, but enough to move a mouth."""
    r = np.random.default_rng(seed); n = int(seconds * 16000); t = np.arange(n) / 16000
    x = np.convolve(r.standard_normal(n), np.ones(8) / 8, "same") * (np.sin(2 * np.pi * 3 * t) > 0) * 0.2
    x[n // 2:n // 2 + 8000] = 0
    return x.astype(np.float32)


@pytest.mark.parametrize("model", ["tiny", "nano"])
def test_whole_clip(model):
    x = speech_like(); f = animate(x, model=model, seed=1)
    assert f.shape == (len(x) // 640, 118) and f.dtype == np.float32 and np.isfinite(f).all()
    assert f[:, LAYOUT["jaw"]].std() > 1e-3          # the mouth moves
    if model == "nano":
        assert not f[:, LAYOUT["chest"]].any() and not f[:, LAYOUT["left_eye"]].any() and not f[:, LAYOUT["travel"]].any()


def test_same_seed_same_motion():
    x = speech_like()
    a, b, c = animate(x, seed=5), animate(x, seed=5), animate(x, seed=6)
    assert np.array_equal(a, b)
    assert np.abs(a[:, LAYOUT["jaw"]] - c[:, LAYOUT["jaw"]]).max() < 1e-4          # the lips do not depend on the seed
    assert np.abs(a[:, LAYOUT["neck"]] - c[:, LAYOUT["neck"]]).max() > 1e-3          # the head does


@pytest.mark.parametrize("model,ahead", [("tiny", 0.64), ("tiny", 0.16), ("nano", 0.16)])
def test_stream_in_small_chunks(model, ahead):
    x = speech_like(2.0); whole = animate(x, model=model, ahead=ahead, seed=2)
    m = LipSync(model, ahead=ahead, seed=2); parts = [m(x[i:i + 331]) for i in range(0, len(x), 331)] + [m.flush()]
    assert np.abs(np.concatenate(parts) - whole).max() < 1e-4


@pytest.mark.parametrize("ahead", sorted(AHEAD))
def test_every_setting_of_audio_ahead(ahead):
    x = speech_like(1.5); m = LipSync("tiny", ahead=ahead, seed=3); f = np.concatenate([m(x), m.flush()])
    assert f.shape == (len(x) // 640, 118) and np.isfinite(f).all()


def test_frames_arrive_when_promised():
    x = speech_like(2.0); m = LipSync("tiny", ahead=0.16, seed=0); got = 0
    for i in range(0, len(x), 640):
        got += len(m(x[i:i + 640])); assert got >= i // 640 + 1 - m.delay_frames


@pytest.mark.parametrize("model", ["tiny", "nano"])
def test_arkit_weights(model):
    f = animate(speech_like(), model=model, seed=1); a = Arkit(model); w = a(f)
    assert w.shape == (len(f), 51) and len(a.names) == 51 and w.min() >= 0 and w.max() <= 1
    jaw = w[:, a.index["jawOpen"]]
    assert np.corrcoef(jaw, np.clip(f[:, 103] - a.rest[103], 0, None))[0, 1] > 0.99          # jawOpen is the jaw
    assert np.abs(a(a.rest)).max() < 1e-6          # the resting face is all zeros
    assert np.array_equal(a(f[7]), w[7]) and np.array_equal(Arkit(model)(f[::-1])[::-1], w)          # a frame's weights do not depend on the frames before it


def test_arkit_eyes_and_jaw_scale():
    a = Arkit("tiny"); f = np.tile(a.rest, (3, 1)).astype(np.float32); f[1, 103] += 0.35; f[2, 109] = 0.25; w = a(f)
    assert w[1, a.index["jawOpen"]] == pytest.approx(1.0) and w[2, a.index["eyeLookDownLeft"]] == pytest.approx(0.5) and w[2, a.index["eyeLookUpLeft"]] == 0
