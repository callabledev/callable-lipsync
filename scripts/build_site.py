"""The project page as a static site: examples/browser with the models and the engine next to it, in _site/.

    python scripts/build_site.py          # then: npx wrangler deploy   (wrangler.jsonc serves _site/ at /lipsync)
    python -m http.server -d _site 8000   # to look at it locally

In the repository the page reads ../../models and ../../js; in the site everything sits beside index.html, so the
same files work under any path the site is mounted at.
"""
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent.parent
out = root / "_site"
if out.exists():
    shutil.rmtree(out)
shutil.copytree(root / "examples" / "browser", out, ignore=shutil.ignore_patterns("README.md", "_*"))
shutil.copytree(root / "models", out / "models")
for name in ("engine.js", "arkit.js", "index.js", "web.js", "web-inline.js", "talkinghead.js"):          # the package's modules, beside the page
    shutil.copy(root / "js" / name, out / name)
shutil.copytree(root / "files", out / "files")
for name, swaps in {"app.js": [("'../../models/'", "'./models/'"), ("'../../js/web.js'", "'./web.js'")],
                    "agent.js": [("'../../models/'", "'./models/'"), ("'../../js/web.js'", "'./web.js'"), ("'../../js/talkinghead.js'", "'./talkinghead.js'"), ("'../../js/index.js'", "'./index.js'")],
                    "avatar.js": [("'../../models/'", "'./models/'"), ("'../../js/web.js'", "'./web.js'"), ("'../../js/talkinghead.js'", "'./talkinghead.js'")],
                    "index.js": [("`../models/${model}/`", "`./models/${model}/`")], "web-inline.js": [("`../models/${model}/`", "`./models/${model}/`")]}.items():          # the Node-only path, also in the bundled worker
    text = (out / name).read_text()
    for a, b in swaps:
        assert a in text, (name, a)
        text = text.replace(a, b)
    (out / name).write_text(text)
left = [p.name for p in out.glob("*.js") if "../" in p.read_text()] + (["index.html"] if "../../" in (out / "index.html").read_text() else [])
assert not left, f"paths still pointing out of the site: {left}"
files = [p for p in out.rglob("*") if p.is_file()]
print(f"{out}: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.0f} MB, largest {max(p.stat().st_size for p in files) / 1e6:.1f} MB")
