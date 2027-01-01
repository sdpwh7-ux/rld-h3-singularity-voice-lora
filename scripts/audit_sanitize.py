"""Offline checks of public files, approved media and optional Hub staging."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import unicodedata
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = "rld-h3-singularity-voice-lora-r64-s200.safetensors"
SHA = "ce85ffb5c16acfb3ba39a1b70ac5256d020e2a784365914edba8a39ebea2b9aa"
SIZE = 322082472
RULES = {
    "private": r"sdp[w]h|vm1[0]3|jian[j]i|localvoice[c]lone|gou[f]ang|\u6784\u65b9|wei[h]eng"
               r"|k[p]\.rldgo\.com|agy-aud[i]t|claude[-]bot|orca[_]session|vgp[u]-h3|\u51b7\u77e5\u8bc6"
               r"|book[_]cover|female[_]mom|anchor[_]real|zhou[m]ing|zhou[q]ing|track[_ ]a[_ ]anchor",
    "address": r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)|\.24[1]\b|(?:fc|fd|fe80)[\da-f]{0,2}::",
    "path": r"(?:file[:]/|/(?:us[e]rs|home|srv|root|content|private|tmp|vol|opt|mnt|var|dev/shm)/"
            r"|[a-z]:\\(?:users|windows)\\|~/[a-z])",
    "secret": r"(?:hf[_][a-z0-9]{14,}|(?:sk[-]|gh[pousr]_|github[_]pat_|AKI[A])[a-z0-9_-]{14,})"
              r"|-----BEGIN [A-Z ]*PRIVATE KE[Y]-----|(?:password|api[_-]?key|token|secret)\W{1,6}[a-z0-9_-]{12,}"
              r"|https?://[^/\s]+:[^/\s]+@|bear[e]r\s+[\w.-]{12,}",
    "emoji": r"[\U0001f000-\U0001faff\u2600-\u27bf\ufe0f\u20e3\u200d]",
    "cliche": r"\b(?:del[v]e|revolutio[n]ary|gam[e][ -]chang(?:er|ing)|seam[l]ess(?:ly)?|unle[a]sh\w*"
              r"|emp[o]wer\w*|in today's fast[- ]paced|ground[b]reaking)\b"
              r"|\u8d4b\u80fd|\u98a0\u8986|\u91cd\u78c5|\u6ee1\u8d2f|\u8def\u7531\u94c1\u5f8b",
}
PATTERNS = {k: re.compile(v, re.I) for k, v in RULES.items()}


def issues(text):
    normalized = unicodedata.normalize("NFKC", unquote(text))
    return {k for k, p in PATTERNS.items() if p.search(normalized)}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_weight(path):
    if path.stat().st_size != SIZE or digest(path) != SHA:
        raise ValueError("Checkpoint size or digest mismatch")
    with path.open("rb") as f:
        length = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(length))
        if issues(json.dumps(header)):
            raise ValueError("Unsafe tensor header")
        prefixes = [f"blocks.{i}" for i in range(25, 50)] + [f"token_refiner.blocks.{i}" for i in range(2)]
        for prefix in prefixes:
            for module in ("attn.out_proj", "attn.qkv_proj", "mlp.fc1", "mlp.fc2"):
                root = f"diffusion_model.{prefix}.{module}."
                alpha = header[root + "alpha"]
                f.seek(8 + length + alpha["data_offsets"][0])
                if alpha["dtype"] != "F32" or struct.unpack("<f", f.read(4))[0] != 64:
                    raise ValueError("Unexpected alpha")
                for side, axis in (("down", 0), ("up", 1)):
                    tensor = header[root + f"lora_{side}.weight"]
                    if tensor["dtype"] != "BF16" or tensor["shape"][axis] != 64:
                        raise ValueError("Unexpected rank or dtype")
        if len(header) != 325:
            raise ValueError("Unexpected tensor count")


def scan(root=ROOT, require_hub=False):
    bad = []
    hub = root / "hf_staging"
    manifest = json.loads((root / "HF_RELEASE_MANIFEST.json").read_text(encoding="utf-8"))
    if (manifest["filename"], manifest["sha256"], manifest["bytes"]) != (WEIGHT, SHA, SIZE):
        bad.append("Incorrect checkpoint manifest")
    inventory = root / "assets/demos/media.json"
    media = json.loads(inventory.read_text(encoding="utf-8"))
    if digest(inventory) != "298be430fd4c500ece3b715dfb4e10dc214fb5376893712a775f6317174b1ee4":
        bad.append("Review the modified media inventory")
    for name in media:
        if not (inventory.parent / name).is_file():
            bad.append("Missing preview or portrait")
    if require_hub or hub.exists():
        required = ("README.md", "MODEL_CARD.md", WEIGHT, "HF_RELEASE_MANIFEST.json", "LICENSE",
                    "workflows/single.json", "workflows/dual.json",
                    "scripts/verify_workflow_order.py", "assets/measurements.csv",
                    "docs/hf_blog_en.md", "docs/hf_blog_zh.md", "assets/demos/DEMO_MANIFEST.md")
        copies = [p.relative_to(root) for p in (root / "assets").rglob("*") if p.is_file()]
        if any(not (hub / name).is_file() for name in (*required, *copies)):
            bad.append("Incomplete Hub staging")
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if rel.parts[0] == ".git":
            continue
        if path.is_symlink():
            bad.append(f"Symlink at {rel}")
            continue
        if issues(rel.as_posix()):
            bad.append("Unsafe filename")
        if path.is_dir() or "__pycache__" in rel.parts and path.suffix == ".pyc":
            continue
        if path == hub / WEIGHT:
            try:
                check_weight(path)
            except ValueError as error:
                bad.append(str(error))
            continue
        if path.stat().st_size >= 2_000_000 or path.suffix.lower() == ".safetensors":
            bad.append(f"Size or weight violation in {rel}")
            continue
        if rel.parts[0] == "hf_staging":
            source = root / rel.relative_to("hf_staging")
            if path == hub / "README.md":
                source = root / "MODEL_CARD.md"
            if not source.is_file() or source.is_symlink() or digest(path) != digest(source):
                bad.append(f"Unexpected or stale Hub file in {rel}")
            continue
        if path.parent == inventory.parent and path.name in media:
            if media[path.name] != {"bytes": path.stat().st_size, "sha256": digest(path)}:
                bad.append(f"Changed media in {rel}")
            continue
        if path.suffix == ".png" and rel.parts[:2] == ("assets", "figures"):
            from PIL import Image
            with Image.open(path) as im:
                if im.size != (3600, 1920) or any(abs(i-300) > .1 for i in im.info.get("dpi", (0, 0))):
                    bad.append(f"Unexpected image size in {rel}")
                value = str(im.info)
                im.verify()
        elif path.name in {".gitignore", "LICENSE"} or path.suffix in {".py", ".md", ".txt", ".svg", ".json", ".csv"}:
            try:
                value = path.read_text(encoding="utf-8")
                if path.suffix == ".json":
                    value += "\n" + json.dumps(json.loads(value), ensure_ascii=False)
            except ValueError:
                bad.append(f"Invalid text or JSON in {rel}")
                continue
        else:
            bad.append(f"Unapproved format in {rel}")
            continue
        for category in sorted(issues(value)):
            bad.append(f"{category} in {rel}")
    return bad


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-hub", action="store_true")
    problems = scan(require_hub=parser.parse_args().require_hub)
    if problems:
        raise SystemExit("\n".join(problems))
    print("PASS  private=0  address=0  path=0  secret=0  emoji=0  cliche=0  media=0  size=0")
