"""Reproduce the two directory-only controls from synthetic exported catalogs.

Usage: python3 scripts/discovery-peer-rows.py CATALOGS OUTPUT HERMES_CATALOG CLAW_DIRECTORY CLAW_HINTS
Requires snowballstemmer 3.2.1 and Bun. See docs/tool-discovery-eval.md for pins.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected upstream source {path}. Check the documented revision.")
    return data.decode("utf8")


def hermes_renderer(path):
    pinned(path, "aeece26e6c04b25c38c31297d9f6cce6fa50fae10d068ad63c94bc3452e8418d")
    spec = importlib.util.spec_from_file_location("hermes_catalog", path)
    renderer = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = renderer
    spec.loader.exec_module(renderer)
    # All inputs have already passed the same worker's scope check.
    renderer.hidden_declared_sources = lambda: []
    renderer._registry_toolset = lambda name: "mcp-" + name.split("_")[0]
    return renderer.build_catalog_listing_with_form


def openclaw_renderer(directory, hints, work):
    source = pinned(directory, "a53f8329665b51f7d084ebab422a73d484611bac739ecec882c619d484a3e026").splitlines()
    schema = pinned(hints, "ec2ad9b98d5b5cbcc92236bf5c0b8ee94ce8e79f87dd77481f89b13df4838877").splitlines()
    # Extract the pinned pure functions only. The fixtures have ASCII input,
    # so JS slice suffices for the UTF-16 helper.
    (work / "schema.ts").write_text(
        'const isRecord=(o:any)=>o!==null&&typeof o==="object"&&!Array.isArray(o);\n'
        + "\n".join(schema[1:])
    )
    ts = """import {compactCompleteToolInputHint} from './schema.ts';
const truncateUtf16Safe=(s:string,n:number)=>s.slice(0,n)
"""
    for first, last in [(37, 52), (199, 204), (292, 525)]:
        ts += "\n".join(source[first-1:last]) + "\n"
    ts += """
const entries = JSON.parse(await Bun.stdin.text()).map(({function:f}) => ({
  source: "mcp", id: "mcp:" + f.name.split("_")[0] + ":" + f.name,
  name: f.name, sourceName: f.name.split("_")[0],
  description: f.description, parameters: f.parameters,
}))
console.log(formatMcpToolDirectory(entries))
"""
    path = work / "render.ts"
    path.write_text(ts)
    return path


def render(catalogs, output, hermes, directory, hints):
    listing = hermes_renderer(hermes)
    with tempfile.TemporaryDirectory() as work:
        script = openclaw_renderer(directory, hints, Path(work))
        files = sorted(catalogs.glob("*.json"))
        if not files:
            raise ValueError("No exported catalogs")
        for path in files:
            definitions = json.loads(path.read_text())
            text, _ = listing(definitions)
            rows = "\n".join(text.splitlines()[1:]).replace("`tool_search`", "search_tools")
            proc = subprocess.run(["bun", "run", str(script)], input=json.dumps(definitions),
                                  text=True, stdout=subprocess.PIPE, check=True)
            claw = "\n".join(re.sub("^- mcp:[^:]+:", "- ", row)
                             for row in proc.stdout.splitlines() if row.startswith("- "))
            for label, content in [("openclaw", claw), ("hermes", rows)]:
                if not content or "restricted_payroll" in content:
                    raise ValueError(f"Invalid rows for {label} {path.stem}")
                dest = output / label
                dest.mkdir(parents=True, exist_ok=True)
                (dest / (path.stem + ".txt")).write_text(content + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        raise SystemExit(__doc__)
    render(*map(Path, sys.argv[1:]))
