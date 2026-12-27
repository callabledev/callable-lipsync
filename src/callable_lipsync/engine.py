"""callable-lipsync as a stream: 16 kHz audio in, FLAME 2023 Open frames out at 25 fps.

The same engine as js/engine.js, on onnxruntime: every block of the network keeps its past outputs, so a new 40 ms
of audio costs one frame of each block. With the same seed and audio the two give the same motion.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

FRAME = 640          # samples per frame (40 ms at 16 kHz)
LOUD = 1e-5          # the mean square of a frame with sound in it (-50 dB)
HOLD = 10            # frames after the last sound before the mouth is eased shut
BROW_SLOW, BROW_USUAL = 0.04 / 0.6, 0.04 / 5          # per frame: how fast the brows' slow part (0.6 s) and their usual height (5 s) follow
BROW_MOST = 3.0          # mm: the slow part never adds more than this
LIPS_SHUT, LIPS_HOLD, LIPS_FAR = 0.5, 2.0, 4.0          # mm between the lips: as good as shut; where a second closure stops; open for real
LIPS_FIRM, LIPS_SOFT, LIPS_SPAN = -1.2, -0.8, 7          # mm: lips that overlap this much mean to close (m, b, p), and less than this do not; frames from one closure to the next
_M = 0xFFFFFFFF


class _Rng:
    """mulberry32, as in the JavaScript engine (so both draw the same numbers)."""

    def __init__(self, seed):
        self.a = int(seed) & _M

    def many(self, n):
        a = (self.a + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x6D2B79F5)) & np.uint64(_M)
        self.a = int(a[-1]) if n else self.a
        t = ((a ^ (a >> np.uint64(15))) * (a | np.uint64(1))) & np.uint64(_M)
        t = ((t + (((t ^ (t >> np.uint64(7))) * (t | np.uint64(61))) & np.uint64(_M))) & np.uint64(_M)) ^ t
        return ((t ^ (t >> np.uint64(14))) & np.uint64(_M)).astype(np.float64) / 4294967296.0

    def __call__(self):
        return float(self.many(1)[0])


class Engine:
    """The streaming engine. Most users want `callable_lipsync.LipSync`, a thin wrapper around this.

    reset() options:
      known, wait   audio ahead of a frame: the lips use `wait` frames of it (4 = 0.16 s, the model's full view; fewer:
                    silence stands in for the rest), the head `known` frames more past that (12 = 0.64 s in all; 8, 4,
                    0; -4 with wait 0 = none). The nano model always uses wait 4 and has no `known`.
      guide         1 to 3: how strongly head and eyes react to the speech (tiny)
      seed          same seed and audio give the same motion
      smooth        a light filter on chest and travel (1 = off)
      quiet         after 0.4 s without sound the mouth is eased to the model's closed pose, and released as sound returns
      floor         the level of a faint noise added to the audio (1e-4 = -80 dB; 0 = none), so that long digital
                    silence reads as a quiet room
      brows         how much of the brows' extra slow motion to add (0 = none). From speech alone the models get the quick
                    beats of the brows right, but people also raise or lower them and stay there for a second or two, further
                    than the models do: the slow part of the brows' height is made larger by meta.json's `brows.gain`
      steady        how much of the extra closures to take out (0 = none). Between two quick closures the lips open a little, and in people
                    one of the two is usually only a small opening; the models shut the lips there too, which looks like a flutter.
                    So the second closure stays a little open, unless the lips press on each other as for m, b and p
    """

    def __init__(self, path, threads=1, providers=("CPUExecutionProvider",)):
        path = Path(path)
        self.meta = m = json.loads((path / "meta.json").read_text())
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.s = {n: ort.InferenceSession(str(path / f"{n}.onnx"), so, providers=list(providers)) for n in m["graphs"]}
        self.nano = m.get("kind") == "nano"
        if not self.nano:
            tb, T = (path / "tables.bin").read_bytes(), m["tables"]
            self.dig = np.frombuffer(tb, np.float32, int(np.prod(T["dig"]["shape"])), T["dig"]["offset"]).reshape(T["dig"]["shape"])
            self.template = np.frombuffer(tb, np.float32, int(np.prod(T["template"]["shape"])), T["template"]["offset"]).reshape(T["template"]["shape"])
        self.layers, src = [], "e"
        for i, b in enumerate(m["trunk"]):
            self.layers.append(dict(name=f"t{i}", src=src, **b)); src = f"t{i}"
        self.h_name = src
        for i, b in enumerate(m["slow"]):
            self.layers.append(dict(name=f"s{i}", src=src, **b)); src = f"s{i}"
        self.s_name = src
        self.by_name = {l["name"]: l for l in self.layers}
        self.zero = np.zeros(m["width"], np.float32)
        self.closed = np.asarray(m["closed"], np.float64) if m.get("closed") else None
        b = m.get("brows"); self.brow_gain, self.brow_read, self.brow_move = (b["gain"], np.asarray(b["read"], np.float64), np.asarray(b["move"], np.float64)) if b else (0.0, None, None)
        l = m.get("lips"); self.lip_read, self.lip_zero, self.lip_move = (np.asarray(l["read"], np.float64), l["zero"], np.asarray(l["move"], np.float64)) if l else (None, 0.0, None)
        self.reset()

    def reset(self, known=12, wait=4, guide=2.0, temp=1.0, blink_temp=1.0, smooth=0.75, seed=1, hop=None, floor=1e-4, quiet=True, brows=1.0, steady=1.0):
        m = self.meta
        if self.nano:
            wait, known, hop = m["future"], 0, 1
        self.known, self.wait, self.guide, self.temp, self.blink_temp, self.smooth, self.floor, self.quiet = known, wait, guide, temp, blink_temp, smooth, floor, quiet
        self.brows, self.brow_slow, self.brow_usual, self.brow_n = brows, None, None, 0
        self.steady, self.lip_age, self.lip_top, self.lip_keep, self.lip_more = steady, LIPS_SPAN + 1, 0.0, 1.0, 0.0
        self.en, self.en0, self.en_rest, self.last_loud, self.gate = [], 0, np.zeros(0), -1e9, 0.0          # en[k - en0]: is there sound in frame k
        self.hiss, self.rand, self.blink_rand = _Rng(0x5BD1E995), _Rng(seed), _Rng((int(seed) ^ 0x9E3779B9) & _M)          # the noise floor is the same on every run; blinks draw from their own sequence, so the motion does not depend on how the audio was cut into chunks
        self.hop = hop or (m["stride"] if wait == m["future"] and known >= m["stride"] else 1)
        self.audio, self.a0, self.an = np.zeros(0, np.float32), 0, 0          # samples [a0, an) are held
        self.col = {"e": {}}; self.n = {"e": 0}
        for l in self.layers:
            self.col[l["name"]] = {}; self.n[l["name"]] = 0          # each block's outputs per frame, final up to n
        self.naux, self.aux, self.nface, self.face = 0, {}, 0, {}
        self.blink_last, self.blink_start = 0, -1
        self.nb, self.q, self.pose, self.y1, self.y2, self.out = 0, [], {}, None, None, 0
        if not self.nano:
            self.ha = np.zeros((2, 1, m["ahid"]), np.float32); self.hb = np.zeros((2, 1, m["ahid"]), np.float32); self.hx = np.zeros((2, 2, m["hid"]), np.float32)

    # ---- audio in
    def push(self, x):
        x = np.asarray(x, np.float32).reshape(-1)
        e = np.concatenate([self.en_rest, x.astype(np.float64)]); k = len(e) // FRAME
        if k:
            self.en.extend(((e[:k * FRAME].reshape(k, FRAME) ** 2).sum(1) / FRAME > LOUD).tolist())
        if len(self.en) > 4096:          # a long stream: drop what the silence gate no longer reads
            cut = min(len(self.en) - 1024, (self.out if self.nano else self.nface) - HOLD - 1 - self.en0)
            if cut > 0:
                del self.en[:cut]
                self.en0 += cut
        self.en_rest = e[k * FRAME:]
        if self.floor:          # a noise floor: exact digital silence is something the model never heard
            r = self.hiss.many(3 * len(x)).reshape(-1, 3)
            x = (x.astype(np.float64) + 2 * self.floor * (r[:, 0] + r[:, 1] + r[:, 2] - 1.5)).astype(np.float32)
        keep = max(self.a0, self.an - 16 * FRAME)
        self.audio = np.concatenate([self.audio[keep - self.a0:], x]); self.a0 = keep; self.an += len(x)

    def _window(self, f0, f1, end):          # audio of frames [f0, f1), zeros before the stream and from sample `end` on
        x = np.zeros((f1 - f0) * FRAME, np.float32); a, b = max(f0 * FRAME, self.a0, 0), min(f1 * FRAME, end, self.an)
        if b > a:
            x[a - f0 * FRAME:b - f0 * FRAME] = self.audio[a - self.a0:b - self.a0]
        return x

    def _run(self, name, **feeds):
        s = self.s[name]
        return dict(zip([o.name for o in s.get_outputs()], s.run(None, feeds)))

    def _fe(self, f0, f1, end):          # the vectors into the trunk for frames [f0, f1)
        r = self._run("fe", audio=self._window(f0 - 2, f1, end)[None])["e"]
        return [r[i - f0 + 2].copy() for i in range(f0, f1)]

    def _block_cols(self, l, frames, get):          # block l at `frames` from its input's columns
        x = np.empty((len(frames), self.meta["width"], 3), np.float32); d = l["d"]
        for i, t in enumerate(frames):
            for k, tap in enumerate((t - d, t, t + d) if l["ahead"] else (t - 2 * d, t - d, t)):
                x[i, :, k] = get(l["src"], tap)
        y = self._run(l["name"], x=x)["y"]
        return [y[i].copy() for i in range(len(frames))]

    def _final(self, n_e):          # everything the audio up to frame n_e (exclusive) settles for good
        if n_e > self.n["e"]:
            for i, c in enumerate(self._fe(self.n["e"], n_e, n_e * FRAME)):
                self.col["e"][self.n["e"] + i] = c
            self.n["e"] = n_e
        get = lambda name, t: self.zero if t < 0 else self.col[name][t]
        for l in self.layers:
            lim = self.n[l["src"]] - (l["d"] if l["ahead"] else 0)
            if lim > self.n[l["name"]]:
                fr = list(range(self.n[l["name"]], lim))
                for t, c in zip(fr, self._block_cols(l, fr, get)):
                    self.col[l["name"]][t] = c
                self.n[l["name"]] = lim

    def _spec(self, f):          # frame f's features [h, s] from audio up to frame f + wait only, silence after it
        n_e = f + self.wait + 1; lim = {"e": n_e}; sc = {"e": {}}
        for l in self.layers:
            lim[l["name"]] = lim[l["src"]] - (l["d"] if l["ahead"] else 0); sc[l["name"]] = {}
        for i, c in enumerate(self._fe(n_e, f + self.meta["future"] + 1, n_e * FRAME)):
            sc["e"][n_e + i] = c

        def get(name, t):
            if t < 0:
                return self.zero
            if t < lim[name]:
                return self.col[name][t]
            if t not in sc[name]:
                sc[name][t] = self._block_cols(self.by_name[name], [t], get)[0]
            return sc[name][t]
        return get(self.h_name, f), get(self.s_name, f)

    def _mute(self, tt):          # the silence gate's value for frame tt (frames in order)
        for k in range(max(self.en0, tt - HOLD), min(self.en0 + len(self.en) - 1, tt + self.wait) + 1):
            if self.en[k - self.en0]:
                self.last_loud = max(self.last_loud, k)
        self.gate = self.gate + 0.2 * (1 - self.gate) if self.last_loud < tt - HOLD else self.gate * 0.45
        return self.gate if self.quiet and self.closed is not None else 0.0

    def _raise(self, expr, gate):          # one frame's expression (frames in order) with the slow part of the brows' motion made larger
        # gate: how far the face has eased to rest in a silence (a rest is no expression: it is left as it is)
        g = self.brows * self.brow_gain
        if not g:
            return expr
        now = float(expr.astype(np.float64) @ self.brow_read)          # the brows' height, mm
        if not np.isfinite(now):          # broken audio: one bad frame must not stay in the running averages
            return expr
        if self.brow_slow is None:
            self.brow_slow = self.brow_usual = now
        now += gate * (self.brow_usual - now)
        self.brow_n += 1 - gate; first = 1 / max(self.brow_n, 1)          # plain averages until there is enough talking to follow: the first frame alone may be a brow beat
        self.brow_slow += max(first, BROW_SLOW) * (now - self.brow_slow); self.brow_usual += max(first, BROW_USUAL) * (now - self.brow_usual)
        more = BROW_MOST * np.tanh(g * (self.brow_slow - self.brow_usual) / BROW_MOST)
        return (expr + more * self.brow_move).astype(np.float32)

    def _part(self, expr, jaw, gate=0.0):          # one frame's expression and jaw (frames in order), without the extra closures of the lips; gate: how far the mouth is eased shut in a silence
        if self.lip_read is None or not self.steady:
            return expr, jaw
        gap = float(expr.astype(np.float64) @ self.lip_read[:100] + jaw.astype(np.float64) @ self.lip_read[100:]) + self.lip_zero          # mm between the lips; negative: they overlap
        if not np.isfinite(gap):
            return expr, jaw
        self.lip_age += 1; self.lip_top = max(self.lip_top, gap)          # frames since the lips were seen shut, and the furthest they have parted since
        if gap >= LIPS_FAR:          # a real opening: the next closure is one of its own
            self.lip_age = LIPS_SPAN + 1
        room = max(min(self.lip_top, LIPS_HOLD) - gap, 0.0); firm = min(max((LIPS_SOFT - gap) / (LIPS_SOFT - LIPS_FIRM), 0.0), 1.0)
        self.lip_keep = min(self.lip_keep, 1.0 - firm) if room else 1.0          # a closure that was let through stays so until the lips part
        if self.lip_age <= LIPS_SPAN and self.lip_top >= LIPS_SHUT + 0.5:
            self.lip_more = self.lip_keep * room
        else:          # too long after the last closure to be an extra one: let go gently
            self.lip_more = min(0.5 * self.lip_more, self.lip_keep * room)
        more = self.lip_more * self.steady * (1.0 - gate)
        if gap + more < LIPS_SHUT and more < 0.05:          # seen shut
            self.lip_age, self.lip_top, self.lip_more = 0, gap, 0.0
        if more < 1e-3:
            return expr, jaw
        return (expr + more * self.lip_move[:100]).astype(np.float32), (jaw + more * self.lip_move[100:]).astype(np.float32)

    # ---- tiny
    def _faces(self, H):          # output frames [nface, nface + H): face, upper face, blinks
        m = self.meta; w = m["width"]; hs = np.empty((H, w), np.float32); fh = np.empty((1, 2 * w, H), np.float32)
        for i in range(H):
            t = self.nface + i
            h, s = (self.col[self.h_name][t], self.col[self.s_name][t]) if self.wait == m["future"] else self._spec(t)
            hs[i] = h; fh[0, :w, i] = h; fh[0, w:, i] = s
        fc = self._run("face", h=hs)["face"].copy()
        gates = []
        for i in range(H):
            gt = self._mute(self.nface + i); gates.append(gt)
            if gt > 1e-3:
                fc[i] = (fc[i].astype(np.float64) + gt * (self.closed - fc[i])).astype(np.float32)
        hd = self._run("head", f=fh); z = hd["z"].copy(); B = m["blink"]
        for i in range(H):
            tt = self.nface + i; bucket = min((tt - self.blink_last) // 5, B["since"] - 1)
            p = 1 / (1 + np.exp(-float(hd["blink"][i, bucket]) / self.blink_temp))
            if (tt - self.blink_last >= B["gap"] or self.blink_start < 0) and self.blink_rand() < p:
                self.blink_start = tt; self.blink_last = tt + 1
            if self.blink_start >= 0 and tt - self.blink_start < B["len"]:
                z[i] += self.template[tt - self.blink_start]
        o = self._run("open", face=fc, z=z)
        for i in range(H):
            self.face[self.nface + i] = (o["expr"][i].copy(), o["jaw"][i].copy(), gates[i])
        self.nface += H

    def _sides(self):          # what the audio sides say for the frames whose features are final
        m = self.meta; w = m["width"]; a, b = self.naux, self.n[self.s_name]; H = b - a
        fw = np.zeros((1, 2 * w, H + 4), np.float32)          # their first convolution reads 4 frames back (zeros before the stream)
        for i in range(H + 4):
            t = a - 4 + i
            if t >= 0:
                fw[0, :w, i] = self.col[self.h_name][t]; fw[0, w:, i] = self.col[self.s_name][t]
        au = self._run("aud", f=fw, ha=self.ha, hb=self.hb); self.ha, self.hb = au["ha2"], au["hb2"]
        for i in range(H):
            self.aux[a + i] = au["aux"][i].copy()
        self.naux = b

    def _block(self):          # the pose of frames [nb * stride, (nb + 1) * stride)
        m = self.meta; S = m["stride"]; K = S + m["look"]; i0 = self.nb * S; hid, D = m["hid"], m["dim"]
        v = np.zeros((35, K), np.float32)
        for k in range(K):
            if k - S >= self.known:
                continue
            v[34, k] = 1; a = self.aux.get(i0 - S + k)
            if a is not None:
                v[:34, k] = a
        bank = min(max((m["look"] - self.known + 3) // 4, 0), m["bank"] - 1)
        c = self._run("ctx", v=v.reshape(1, -1))["c"][bank:bank + 1]
        n = len(self.q); q1 = self.q[-1] if n else np.zeros(D, np.float32); q2 = self.q[-2] if n > 1 else q1
        g = self._run("gru", c=c, q1=q1[None], q2=q2[None], first=np.array([0.0 if n else 1.0], np.float32), hx=self.hx)
        self.hx = g["hx2"]; h = g["h"].copy(); q = np.zeros(D, np.float32)
        guide, temp = np.array(self.guide, np.float32), np.array(self.temp, np.float32)
        for d in range(D):
            p = self._run("digit", h=h, d=np.array(d, np.int64), guide=guide, temp=temp)["p"]
            u, acc, L = self.rand(), 0.0, m["levels"][d]; t = L - 1
            for i in range(L - 1):
                acc += float(p[i])
                if u < acc:
                    t = i; break
            h += self.dig[d * m["Lm"] + t]
            q[d] = (t - m["half"][d]) / m["half"][d]
        self.q.append(q); self.q = self.q[-m["dec_blocks"]:]
        pose = self._run("vqdec", q=np.stack(self.q)[None])["pose"]; body = (0, 1, 2, 12, 13, 14)
        for j in range(S):
            p = pose[j].copy()
            if self.smooth < 1:
                if self.y1 is None:
                    self.y1 = [float(p[b]) for b in body]; self.y2 = list(self.y1)
                for k, b in enumerate(body):
                    self.y1[k] += self.smooth * (float(p[b]) - self.y1[k]); self.y2[k] += self.smooth * (self.y1[k] - self.y2[k]); p[b] = self.y2[k]
            self.pose[i0 + j] = p
        self.nb += 1

    def _forget(self):
        old = self.out - 160
        if old >= 0:
            self.aux.pop(old, None)
            for c in self.col.values():
                c.pop(old, None)

    def _step_nano(self):
        m = self.meta; done = []; have = self.an // FRAME
        if have > self.n["e"]:
            self._final(have)
        lim = min(self.n[self.h_name], self.n[self.s_name])
        while self.out < lim:
            H = min(8, lim - self.out)
            o = self._run("out", h=np.stack([self.col[self.h_name][self.out + i] for i in range(H)]), s=np.stack([self.col[self.s_name][self.out + i] for i in range(H)]))
            for i in range(H):
                fc = np.concatenate([o["expr"][i], o["jaw"][i]]); gt = self._mute(self.out)
                if gt > 1e-3:
                    fc = (fc.astype(np.float64) + gt * (self.closed - fc)).astype(np.float32)
                d = np.zeros(118, np.float32); d[:100], d[103:106] = self._part(self._raise(fc[:100], gt), fc[100:], gt); d[106:109] = o["rot"][i]          # the head's rotation goes on the neck
                done.append(d); self._forget(); self.out += 1
        return done

    def step(self):
        """Runs whatever the audio pushed so far allows; returns the new frames, in order, as an array (n, 118)."""
        if self.nano:
            done = self._step_nano()
        else:
            m = self.meta; S = m["stride"]; done = []; have = self.an // FRAME
            n_e = (have - m["future"]) // self.hop * self.hop + m["future"] if self.hop > 1 else have
            if n_e > self.n["e"]:
                self._final(n_e)
            H = min(n_e - self.wait, self.n[self.s_name] if self.wait == m["future"] else 10 ** 9) - self.nface
            for i in range(0, max(H, 0), 8):
                self._faces(min(8, H - i))
            if self.n[self.s_name] > self.naux:
                self._sides()
            while self.nb * S < self.nface and self.naux >= self.nb * S + self.known:
                self._block()
            while self.out < self.nface and self.out < self.nb * S:
                (expr, jaw, gate), p = self.face.pop(self.out), self.pose.pop(self.out)
                d = np.zeros(118, np.float32); d[:100], d[103:106] = self._part(self._raise(expr, gate), jaw, gate); d[100:103] = p[:3]; d[106:118] = p[3:15]
                done.append(d); self._forget(); self.out += 1
        return np.stack(done) if done else np.zeros((0, 118), np.float32)
