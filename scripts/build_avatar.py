"""The 3D avatar of the demo pages, made web-sized from TalkingHead's CC0 "mpfb.glb" (made with Blender and MPFB/MakeHuman).

    python scripts/build_avatar.py mpfb.glb examples/browser/assets/avatar.glb

Same meshes, rig and blend shapes (all 52 ARKit shapes and the 15 Oculus visemes); the iris browner, the tongue darker, the teeth and gums a little. Smaller: textures at most 1024 px,
JPEG where opaque (PNG where they have transparency); blend shapes stored sparse (only the vertices they move) and as
16-bit (positions) and 8-bit (normals, where every change fits) integers (KHR_mesh_quantization). Needs numpy and Pillow.
"""
import io
import json
import struct
import sys

import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
raw = open(src, "rb").read()
n = struct.unpack("<I", raw[12:16])[0]
gl = json.loads(raw[20 : 20 + n])
binary = raw[20 + n + 8 :]
assert len(gl["buffers"]) == 1 and "uri" not in gl["buffers"][0], "one embedded buffer (a .glb with no external .bin)"
odd = {"EXT_meshopt_compression", "KHR_draco_mesh_compression", "EXT_texture_webp", "KHR_texture_basisu"} & set(gl.get("extensionsUsed", []))
assert not odd, f"not supported (they refer to bufferViews this script renumbers): {odd}"
views, accs = gl["bufferViews"], gl["accessors"]
out = bytearray()
new_views = []


def view_bytes(i):
    v = views[i]
    return binary[v.get("byteOffset", 0) : v.get("byteOffset", 0) + v["byteLength"]]


def put(data, target=None, stride=None):
    while len(out) % 4:
        out.append(0)
    v = {"buffer": 0, "byteOffset": len(out), "byteLength": len(data)}
    if target:
        v["target"] = target
    if stride:
        v["byteStride"] = stride
    out.extend(data)
    new_views.append(v)
    return len(new_views) - 1


def read_dense(a):
    A = accs[a]
    v = views[A["bufferView"]]
    count, off = A["count"], v.get("byteOffset", 0) + A.get("byteOffset", 0)
    assert A["componentType"] == 5126 and A["type"] == "VEC3" and v.get("byteStride", 12) == 12
    return np.frombuffer(binary, np.float32, count * 3, off).reshape(count, 3)


def read_sparse(a):          # -> indices, values
    A = accs[a]
    assert "bufferView" not in A and A["componentType"] == 5126
    s = A["sparse"]
    it = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}[s["indices"]["componentType"]]
    iv, vv = views[s["indices"]["bufferView"]], views[s["values"]["bufferView"]]
    idx = np.frombuffer(binary, it, s["count"], iv.get("byteOffset", 0) + s["indices"].get("byteOffset", 0))
    val = np.frombuffer(binary, np.float32, s["count"] * 3, vv.get("byteOffset", 0) + s["values"].get("byteOffset", 0)).reshape(-1, 3)
    return idx.astype(np.uint32), val


targets = set()
for m in gl["meshes"]:
    for p in m["primitives"]:
        for t in p.get("targets", []):
            for k, a in t.items():
                targets.add((k, a))
moved = {}          # accessor -> its replacement (built after the other views are copied)
for k, a in sorted(targets, key=lambda x: (x[1], x[0])):          # in a fixed order: the same input gives the same file
    A = accs[a]
    if "sparse" in A:
        idx, val = read_sparse(a)
    else:
        d = read_dense(a)
        idx = np.nonzero(np.abs(d).max(1) > 0)[0].astype(np.uint32)
        val = d[idx]
    keep = np.abs(val).max(1) > (1e-5 if k == "POSITION" else 1e-3)
    idx, val = idx[keep], val[keep]
    if k == "POSITION":
        assert np.abs(val).max(initial=0) < 1, "a position delta of a metre or more"
        q, ct = np.round(val * 32767).astype(np.int16), 5122
    elif np.abs(val).max(initial=0) <= 1:          # a normal's change fits 8 bits
        q, ct = np.round(val * 127).astype(np.int8), 5120
    else:          # it can reach 2 (one unit vector minus another): kept as it was, in floats
        q, ct = val.astype(np.float32), 5126
    moved[a] = (idx, q, ct, A["count"])

old_to_new = {}
skip = set()
for a in moved:
    A = accs[a]
    if "bufferView" in A:
        skip.add(A["bufferView"])
    if "sparse" in A:
        skip.add(A["sparse"]["indices"]["bufferView"])
        skip.add(A["sparse"]["values"]["bufferView"])
for j, B in enumerate(accs):          # the views of the blend shapes rewritten below hold nothing else
    used = [B.get("bufferView")] + ([B["sparse"]["indices"]["bufferView"], B["sparse"]["values"]["bufferView"]] if "sparse" in B else [])
    assert j in moved or not skip.intersection(used), "a blend shape's bufferView is shared with another accessor"
images = {i["bufferView"] for i in gl.get("images", []) if "bufferView" in i}
source = lambda t: gl["images"][gl["textures"][t["index"]]["source"]].get("bufferView")          # a material texture slot -> its image's view
data_maps = {source(m[k]) for m in gl.get("materials", []) for k in ("normalTexture", "occlusionTexture") if k in m} | {source(m["pbrMetallicRoughness"]["metallicRoughnessTexture"]) for m in gl.get("materials", []) if "metallicRoughnessTexture" in m.get("pbrMetallicRoughness", {})}          # embedded images (one by URI stays as it is)
for i, v in enumerate(views):          # every other view as it was (images re-encoded)
    if i in skip:
        continue
    data = view_bytes(i)
    if i in images:
        img = next(x for x in gl["images"] if x.get("bufferView") == i)
        im = Image.open(io.BytesIO(data))
        if im.mode not in ("RGB", "RGBA", "L", "LA", "P"):          # 16-bit and other modes: kept as they are
            old_to_new[i] = put(data, v.get("target"), v.get("byteStride"))
            continue
        im.thumbnail((1024, 1024), Image.LANCZOS)
        if img.get("name") == "brown_eye":          # MakeHuman's brown iris is nearly red: its hue moves to a warm brown (the sclera, unsaturated, stays)
            rgba = np.asarray(im.convert("RGBA")).astype(np.float32) / 255
            hsv = np.asarray(im.convert("RGB").convert("HSV")).astype(np.float32) / 255
            iris = np.clip((hsv[..., 1] - 0.25) / 0.2, 0, 1)[..., None]
            hsv2 = hsv.copy(); hsv2[..., 0] = 0.075; hsv2[..., 1] *= 0.75
            rgb2 = np.asarray(Image.fromarray((hsv2 * 255).round().astype(np.uint8), "HSV").convert("RGB")).astype(np.float32) / 255
            rgba[..., :3] = rgba[..., :3] * (1 - iris) + rgb2 * iris
            im = Image.fromarray((rgba * 255).round().astype(np.uint8), "RGBA")
        buf = io.BytesIO()
        if i in data_maps or (im.mode in ("RGBA", "LA", "P") and im.convert("RGBA").getextrema()[3][0] < 255):          # normal and other data maps, and anything with transparency: PNG
            im.convert("RGBA").save(buf, "PNG", optimize=True)
            img["mimeType"] = "image/png"
        else:
            im.convert("RGB").save(buf, "JPEG", quality=88, optimize=True)
            img["mimeType"] = "image/jpeg"
        data = buf.getvalue()
        print(f"{img.get('name')}: {v['byteLength'] / 1e6:.2f} -> {len(data) / 1e6:.2f} MB, {im.size}, {img['mimeType']}")
    old_to_new[i] = put(data, v.get("target"), v.get("byteStride"))
for A in accs:
    if "bufferView" in A and A["bufferView"] in old_to_new:
        A["bufferView"] = old_to_new[A["bufferView"]]
    if "sparse" in A and A["sparse"]["values"]["bufferView"] in old_to_new:          # a sparse accessor kept as it is
        for part in ("indices", "values"):
            A["sparse"][part]["bufferView"] = old_to_new[A["sparse"][part]["bufferView"]]
for img in gl.get("images", []):
    if "bufferView" in img:
        img["bufferView"] = old_to_new[img["bufferView"]]
for a, (idx, q, ct, count) in moved.items():
    A = accs[a]
    A.pop("bufferView", None)
    A.pop("byteOffset", None)
    small = idx.max(initial=0) < 65536
    num = float if ct == 5126 else int
    A.update(componentType=ct, normalized=ct != 5126, count=count, min=[num(x) for x in q.min(0, initial=0)], max=[num(x) for x in q.max(0, initial=0)])
    if not len(idx):          # a shape that moves nothing: one zero entry (a sparse accessor needs at least one)
        idx, q, small = np.zeros(1, np.uint32), np.zeros((1, 3), q.dtype), True
    A["sparse"] = {"count": int(len(idx)), "indices": {"bufferView": put((idx.astype(np.uint16) if small else idx).tobytes()), "componentType": 5123 if small else 5125}, "values": {"bufferView": put(q.tobytes())}}
gl["bufferViews"] = new_views
while len(out) % 4:
    out.append(0)
gl["buffers"] = [{"byteLength": len(out)}]
for e in ("extensionsUsed", "extensionsRequired"):
    gl[e] = sorted(set(gl.get(e, [])) | {"KHR_mesh_quantization"})
TINT = {"Human.tongue01": [0.55, 0.5, 0.5], "Human.teeth_base": [0.9, 0.88, 0.86]}          # tongue darker, teeth and gums (one texture) a little: as in a mouth's shade
for m in gl["materials"]:
    if m.get("name") in TINT:
        m.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = TINT[m["name"]] + [1.0]
gl["asset"]["copyright"] = "CC0: TalkingHead's mpfb.glb (Blender + MPFB), resized and quantized by callable-lipsync's scripts/build_avatar.py"
js = json.dumps(gl, separators=(",", ":")).encode()
js += b" " * (-len(js) % 4)
glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(out), 0x004E4942) + bytes(out)
open(dst, "wb").write(glb)
print(f"{dst}: {len(raw) / 1e6:.1f} -> {len(glb) / 1e6:.1f} MB")
