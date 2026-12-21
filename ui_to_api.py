"""Convert ComfyUI UI-format workflow JSON (frontend save format) to API format.

UI format: {"nodes": [{"id", "type", "inputs": [{"name","link","type"}],
           "outputs": [...], "widgets_values": [...], "title"?}], "links": [[id, from, slot, to, to_slot, type]], ...}
API format: {"<node_id>": {"class_type": "<type>", "inputs": {...}, "_meta": {"title"?}}}

Widget mapping follows the frontend's own rule: for each node, the ordered widget
fields are ``input.required`` keys then ``input.optional`` keys from /object_info;
a field that has a named, linked input is wired (skipped), every other field
consumes the next value from ``widgets_values`` positionally.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple
from urllib.request import urlopen

# Annotation node types that carry no execution meaning.
DROP_TYPES = {"Note", "MarkdownNote", "Reroute"}


def fetch_object_info(host: str, timeout: float = 30.0) -> Dict[str, Any]:
    with urlopen(f"{host.rstrip('/')}/object_info", timeout=timeout) as resp:
        return json.load(resp)


# object_info specs that denote widget values (everything else is a link slot).
_WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


def _is_widget_spec(val: Any) -> bool:
    if isinstance(val, str):
        return val in _WIDGET_TYPES
    if isinstance(val, list):
        # ["INT", {meta}] / ["COMBO", {meta}] — typed spec with metadata.
        if val and isinstance(val[0], str) and val[0] in _WIDGET_TYPES:
            return True
        # [[option, ...], {meta}] or [option, ...] — option lists are widgets.
        if len(val) == 2 and isinstance(val[0], list) and isinstance(val[1], dict):
            return True
        if val and all(isinstance(x, str) for x in val):
            return True
        return False
    if isinstance(val, dict):
        return True  # {"default": ..., "options": [...], ...} forms
    return False


def _widget_fields(spec: Dict[str, Any]) -> List[str]:
    """Ordered widget-capable field names for a node class."""
    inp = spec.get("input", {}) if isinstance(spec, dict) else {}
    fields: List[str] = []
    for section in ("required", "optional"):
        for name, val in (inp.get(section) or {}).items():
            if _is_widget_spec(val):
                fields.append(name)
    return fields


def _is_wired(node: Dict[str, Any], field: str) -> bool:
    for inp in node.get("inputs", []) or []:
        if inp.get("name") == field and inp.get("link") is not None:
            return True
    return False


def convert(workflow: Dict[str, Any], object_info: Dict[str, Any]) -> Dict[str, Any]:
    links = {int(l[0]): l for l in workflow.get("links", []) or [] if isinstance(l, list) and len(l) >= 5}
    out: Dict[str, Any] = {}
    for node in workflow.get("nodes", []) or []:
        ntype = node.get("type")
        if not ntype or ntype in DROP_TYPES:
            continue
        nid = str(node.get("id"))
        inputs: Dict[str, Any] = {}
        # Wired inputs first.
        for inp in node.get("inputs", []) or []:
            link = inp.get("link")
            if link is None:
                continue
            l = links.get(int(link))
            if not l:
                continue
            inputs[inp["name"]] = [str(l[1]), int(l[2])]
        # Positional widgets for everything not wired.
        spec = object_info.get(ntype)
        widgets = list(node.get("widgets_values") or [])
        if spec is not None:
            for field in _widget_fields(spec):
                if _is_wired(node, field):
                    continue
                if not widgets:
                    break
                inputs[field] = widgets.pop(0)
        else:
            # Unknown class (e.g. a virtual subgraph node absent from /object_info):
            # map widgets onto the node's own declared inputs by type + naming.
            declared = [
                (i.get("name"), str(i.get("type") or ""))
                for i in node.get("inputs", []) or []
                if i.get("name") and i.get("link") is None and i.get("name") not in inputs
            ]
            taken = set()
            for wv in widgets:
                if isinstance(wv, bool):
                    target = next((n for n, t in declared if t == "BOOLEAN" and n not in taken), None)
                elif isinstance(wv, str):
                    if wv.endswith((".safetensors", ".pth", ".ckpt", ".gguf", ".pt", ".bin", ".onnx")):
                        target = next((n for n, t in declared if t in ("COMBO", "STRING") and n not in taken), None)
                    elif "text" in [n for n, _ in declared] and "text" not in taken:
                        target = "text"
                    else:
                        target = next((n for n, t in declared if t == "STRING" and n not in taken), None)
                elif isinstance(wv, (int, float)):
                    want = "INT" if isinstance(wv, int) else "FLOAT"
                    target = next((n for n, t in declared if t == want and n not in taken), None)
                else:
                    target = None
                if target:
                    inputs[target] = wv
                    taken.add(target)
        # Leftover widgets (unknown class or extra values) attach positionally
        # under their declared names when we can, else keep them out (never guess).
        meta = {}
        title = (node.get("title") or "").strip()
        if title:
            meta["title"] = title
        entry: Dict[str, Any] = {"class_type": ntype, "inputs": inputs}
        if meta:
            entry["_meta"] = meta
        out[nid] = entry
    return out


def convert_file(path: str, host: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    wf = json.loads(open(path, encoding="utf-8").read())
    oi = fetch_object_info(host)
    return convert(wf, oi), oi


if __name__ == "__main__":
    import sys
    host = sys.argv[2] if len(sys.argv) > 2 else "http://comfyui.llm.intarweb.internal:8188"
    api, _ = convert_file(sys.argv[1], host)
    print(json.dumps(api, indent=1)[:4000])