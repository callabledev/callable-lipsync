import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from callable_lipsync import AHEAD, LAYOUT, Arkit, Gnm, LipSync, animate
from callable_lipsync.arkit import _data_path
from callable_lipsync.gnm import _data_path as _gnm_path

ARKIT_JS = next((d / "js" / "arkit.js" for d in Path(__file__).resolve().parents if (d / "js" / "arkit.js").exists()), None)          # the source tree's (CI runs these tests from a copy, against the installed package)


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
    assert np.corrcoef(w[:, a.index["jawOpen"]], f[:, 103])[0, 1] > 0.99          # jawOpen follows the jaw
    mouth = [i for i, n in enumerate(a.names) if n.startswith(("jaw", "mouth")) or n == "cheekPuff"]
    assert np.abs(a(a.rest)[mouth]).max() < 1e-6 and a(a.rest).max() < 0.1          # the resting face: the mouth all zeros, the eyes a little narrower than when talking
    assert np.array_equal(a(f[7]), w[7]) and np.array_equal(Arkit(model)(f[::-1])[::-1], w)          # a frame's weights do not depend on the frames before it


def test_arkit_jaw_and_eyes():
    a = Arkit("tiny"); f = np.tile(a.rest, (4, 1)).astype(np.float32); f[1, 103] += 0.1; f[2, 103] += 0.35; f[3, 109] = 0.25; w = a(f)
    jaw = w[:, a.index["jawOpen"]]
    assert 0.15 < jaw[1] < 0.45 and jaw[2] > 0.8 and w[1:3, a.index["mouthClose"]].max() < 0.1          # opening the jaw opens the mouth on a rig: 0.1 rad is a talking mouth, 0.35 nearly all the way
    pairs = [(a.index[n], a.index[n.replace("Left", "Right")]) for n in a.names if n.endswith("Left") and n.startswith("mouth")]
    assert max(abs(w[1, i] - w[1, j]) for i, j in pairs) < 0.03          # the jaw moves both sides alike: so do the weights (up to the face's own slight asymmetry)
    assert w[3, a.index["eyeLookDownLeft"]] == pytest.approx(0.5) and w[3, a.index["eyeLookUpLeft"]] == 0


def test_arkit_own_rest_and_old_options():
    a = Arkit("tiny"); own = a.rest.copy(); own[109] = 0.0
    assert np.abs(Arkit(rest=own)(own)).max() < 1e-6          # with your own resting face, that face is all zeros, eyes included
    with pytest.warns(DeprecationWarning):
        Arkit("tiny", jaw=0.35)


@pytest.mark.skipif(shutil.which("node") is None or ARKIT_JS is None, reason="needs node and js/arkit.js")
def test_arkit_python_and_javascript_agree(tmp_path):
    f = np.concatenate([animate(speech_like(), model=m, seed=2) for m in ("tiny", "nano")]).astype(np.float32); f.tofile(tmp_path / "f.f32"); n = len(f) // 2
    q = lambda p: json.dumps(str(p)); data = _data_path()          # paths as JS string literals (any platform's); the data the Python side reads
    script = f"""import {{ readFileSync, writeFileSync }} from 'node:fs'; import {{ Arkit }} from {q(ARKIT_JS.as_uri())};
const meta = JSON.parse(readFileSync({q(data / "arkit.json")}, 'utf8')), b = readFileSync({q(data / "arkit.bin")}), buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
const F = new Float32Array(readFileSync({q(tmp_path / "f.f32")}).buffer.slice(0)), out = new Float32Array(F.length / 118 * 51);
for (const [model, i0, i1] of [['tiny', 0, {n}], ['nano', {n}, F.length / 118]]) {{ const a = new Arkit(meta, buf, {{ model }}); for (let i = i0; i < i1; i++) out.set(a.convert(F.subarray(i * 118, i * 118 + 118)), i * 51); }}
writeFileSync({q(tmp_path / "w.f32")}, Buffer.from(out.buffer));"""
    (tmp_path / "check.mjs").write_text(script); subprocess.run(["node", str(tmp_path / "check.mjs")], check=True)
    got = np.fromfile(tmp_path / "w.f32", np.float32).reshape(-1, 51)
    assert np.abs(got - np.concatenate([Arkit("tiny")(f[:n]), Arkit("nano")(f[n:])])).max() < 1e-5


GNM = json.loads((Path(__file__).resolve().parent / "gnm_values.json").read_text())          # real frames, the coefficients they must give, and how GNM's lips and left eyelids move with each coefficient


def test_gnm_values():
    f = np.array(GNM["frames"], np.float32); g = Gnm()(f)
    assert g.expression.shape == (4, 383) and g.rotations.shape == (4, 4, 3) and g.translation.shape == (4, 3)
    assert np.abs(g.expression[:, :350] - np.array(GNM["expression"])).max() < 1e-3 and not g.expression[:, 350:].any()          # tongue shapes and pupil: not predicted
    lips = g.expression @ np.array(GNM["lips"]); lids = g.expression @ np.array(GNM["lids"])          # mm, against GNM's neutral face
    assert lips[0] < -1 and 4 < lips[1] < 6 and lips[2] > 20          # pressed lips, a small opening, the widest
    assert lids[3] < -6 and np.abs(lids[:3]).max() < 1.5          # a blink, and open eyes
    one = Gnm()(f[1])
    assert one.expression.shape == (383,) and one.rotations.shape == (4, 3) and one.translation.shape == (3,) and np.array_equal(one.expression, g.expression[1])


def test_gnm_joints_and_neutral():
    f = np.zeros((2, 118), np.float32); f[1, 100:103] = 1, 2, 3; f[1, 106:118] = np.arange(4, 16); f[1] *= 0.01; g = Gnm()(f)
    assert not any(a.any() for a in Gnm()(f[0])) and np.abs(g.expression[1]).max() == 0          # FLAME's neutral face is GNM's
    assert np.allclose(g.rotations[1].ravel(), np.arange(1, 13) * 0.01) and np.allclose(g.translation[1], [0.13, 0.14, 0.15]) and Gnm().joints == ["neck", "head", "left_eye", "right_eye"]
    assert len(Gnm()(np.zeros((0, 118))).expression) == 0


@pytest.mark.skipif(shutil.which("node") is None or ARKIT_JS is None, reason="needs node and js/gnm.js")
def test_gnm_python_and_javascript_agree(tmp_path):
    f = np.concatenate([animate(speech_like(), model=m, seed=2) for m in ("tiny", "nano")]).astype(np.float32); f.tofile(tmp_path / "f.f32")
    q = lambda p: json.dumps(str(p)); data = _gnm_path()
    script = f"""import {{ readFileSync, writeFileSync }} from 'node:fs'; import {{ Gnm }} from {q((ARKIT_JS.parent / "gnm.js").as_uri())};
const get = async (n) => readFileSync({q(data)} + '/' + n), gnm = await Gnm.load({{ load: get }});
const F = new Float32Array(readFileSync({q(tmp_path / "f.f32")}).buffer.slice(0)), n = F.length / 118, out = new Float32Array(n * 398);
for (let i = 0; i < n; i++) {{ const g = gnm.convert(F.subarray(i * 118, i * 118 + 118)); out.set(g.expression, i * 398); out.set(g.rotations, i * 398 + 383); out.set(g.translation, i * 398 + 395); }}
writeFileSync({q(tmp_path / "g.f32")}, Buffer.from(out.buffer));"""
    (tmp_path / "check.mjs").write_text(script); subprocess.run(["node", str(tmp_path / "check.mjs")], check=True)
    got = np.fromfile(tmp_path / "g.f32", np.float32).reshape(-1, 398); g = Gnm()(f)
    assert np.abs(got - np.concatenate([g.expression, g.rotations.reshape(-1, 12), g.translation], 1)).max() < 1e-5


@pytest.mark.parametrize("model", ["tiny", "nano"])
def test_brows_slow_part_is_larger(model):
    x = np.concatenate([speech_like(6.0, seed=i) for i in range(2)]); m = LipSync(model, seed=1); e = m.engine; on = np.concatenate([m(x), m.flush()])
    e.brow_gain = 0.0; m.reset(seed=1); off = np.concatenate([m(x), m.flush()]); d = on - off
    assert not d[:, 100:].any() and np.abs(d[0]).max() == 0          # the expression only, from the face the model starts with
    more = d[:, :100] @ e.brow_read          # mm
    assert np.abs(d[:, :100] - np.outer(more, e.brow_move)).max() < 1e-4 and 0.05 < np.abs(more).max() < 3          # along one direction, within its limit
    assert np.abs(np.diff(more)).max() < 0.4 * np.abs(more).max()          # slowly
    a = Arkit(model); mouth = [i for i, n in enumerate(a.names) if n.startswith(("jaw", "mouth"))]
    assert np.abs(a(on) - a(off))[:, mouth].max() < 0.01          # the lips stay as they were
    m = LipSync(model, seed=1); m(x[:40000]); m.reset(seed=1); assert np.array_equal(np.concatenate([m(x), m.flush()]), on)          # a new stream starts over


def test_brows_recover_from_a_broken_sample():
    x = np.concatenate([speech_like(4.0, seed=i) for i in range(3)]); x[16000] = np.nan
    f = animate(x, model="nano"); assert not np.isfinite(f).all() and np.isfinite(f[-50:]).all()          # nano forgets what it heard a few seconds ago, and so do its brows


@pytest.mark.parametrize("model", ["tiny", "nano"])
def test_brows_left_alone_in_silence(model):
    quiet = np.zeros(16000 * 4, np.float32); x = np.concatenate([quiet, speech_like(4.0), quiet])
    m = LipSync(model, seed=1); e = m.engine; on = np.concatenate([m(x), m.flush()]); gain, e.brow_gain = e.brow_gain, 0.0; m.reset(seed=1); off = np.concatenate([m(x), m.flush()])
    more = np.abs((on - off)[:, :100] @ e.brow_read)
    muted, given, mute, up = [], [], e._mute, e._raise; e._mute = lambda t: muted.append(mute(t)) or muted[-1]; e._raise = lambda f, g: given.append(g) or up(f, g)
    m.reset(seed=1); m(x); assert len(given) > 200 and max(given) > 0.9 and given == muted[:len(given)]          # each frame with its own silence value
    assert not more[:95].any() and more[100:200].max() > 0.05 and more[-15:].max() < 0.02          # nothing before the first sound, and nothing left a few seconds after the last


def test_brows_setting_limit_and_start():
    x = speech_like(4.0); m = LipSync("nano", seed=1); e = m.engine; gain = e.brow_gain
    m.reset(seed=1); e.brows = 0; none = np.concatenate([m(x), m.flush()]); e.brow_gain = 0.0; m.reset(seed=1); assert np.array_equal(np.concatenate([m(x), m.flush()]), none)          # brows=0 is the model's own motion
    up = lambda mm: (mm * e.brow_move).astype(np.float32); added = lambda f: float((e._raise(f, 0.0) - f) @ e.brow_read)
    e.brow_gain = gain; m.reset(seed=1); [e._raise(up(0), 0.0) for _ in range(100)]; far = [added(up(50)) for _ in range(50)]; assert 2.9 < max(far) < 3.01          # never more than 3 mm
    m.reset(seed=1); start = [added(up(2 if i < 5 else 0)) for i in range(100)]; assert abs(np.mean(start)) < 0.5          # a brow beat in the first frames does not become the usual height
    m.reset(seed=1); [e._raise(up(2), 0.0) for _ in range(5)]; [e._raise(up(0), 1.0) for _ in range(150)]; assert abs(np.mean([added(up(0)) for _ in range(100)])) < 0.5          # nor with a long silence after it


@pytest.mark.skipif(shutil.which("node") is None or ARKIT_JS is None, reason="needs node and js/engine.js")
@pytest.mark.parametrize("model", ["tiny", "nano"])
def test_brows_python_and_javascript_agree(tmp_path, model):
    m = LipSync(model, seed=1); e = m.engine; e.brows = 0; x = np.concatenate([speech_like(4.0), np.zeros(32000, np.float32), speech_like(4.0, seed=1)]); f = np.concatenate([m(x), m.flush()])[:, :100]; f[60] = np.nan
    gate = np.zeros(len(f)); gate[100:150] = 1 - 0.8 ** np.arange(1, 51); gate[150:160] = 0.45 ** np.arange(1, 11)
    m.reset(seed=1); want = np.stack([e._raise(a, g) for a, g in zip(f, gate)]); f.astype("<f4").tofile(tmp_path / "f.f32")
    brows = {"gain": e.brow_gain, "read": e.brow_read.tolist(), "move": e.brow_move.tolist()}; q = lambda p: json.dumps(str(p))
    script = f"""import {{ readFileSync, writeFileSync }} from 'node:fs'; import {{ Engine }} from {q((ARKIT_JS.parent / "engine.js").as_uri())};
const F = new Float32Array(readFileSync({q(tmp_path / "f.f32")}).buffer.slice(0)), gate = {json.dumps(gate.tolist())}, e = Object.create(Engine.prototype);
Object.assign(e, {{ meta: {{ brows: {json.dumps(brows)} }}, brows: 1, browSlow: null, browUsual: null, browN: 0 }}); gate.forEach((g, i) => e.raise(F.subarray(i * 100, i * 100 + 100), g));
writeFileSync({q(tmp_path / "g.f32")}, Buffer.from(F.buffer));"""
    (tmp_path / "check.mjs").write_text(script); subprocess.run(["node", str(tmp_path / "check.mjs")], check=True)
    got = np.fromfile(tmp_path / "g.f32", "<f4").reshape(-1, 100); assert np.nanmax(np.abs(want - f)) > 0.01 and np.array_equal(np.isnan(got), np.isnan(want)) and np.nanmax(np.abs(got - want)) < 1e-5
