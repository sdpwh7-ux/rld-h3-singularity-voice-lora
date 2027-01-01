import csv
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
import xml.etree.ElementTree as ET

from PIL import Image
import yaml

from scripts import audit_sanitize as audit

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "assets/measurements.csv").open() as file:
    ROWS = list(csv.DictReader(file))


def select(kind, **params):
    return [r for r in ROWS if r["kind"] == kind and all(r[k] == str(v) for k, v in params.items())]


class MeasurementTests(unittest.TestCase):
    def test_cliff(self):
        blocks = select("block")
        self.assertEqual([int(b["id"]) for b in blocks], list(range(50)))
        self.assertAlmostEqual(float(blocks[25]["rel_l2"])/float(blocks[24]["rel_l2"]), 1.98, places=2)

    def test_loss_series(self):
        self.assertEqual(len(select("train")), 30)
        self.assertEqual(len(select("dev")), 42)
        ref = select("dev", id="ref_1spk-3s")
        self.assertEqual(min(ref, key=lambda r: float(r["audio_mse"]))["step"], "500")

    def test_external_order(self):
        scores = select("single", id="main", steps=3, strength=1.0)
        self.assertEqual([(int(r["step"]), float(r["full"])) for r in scores],
                         [(200, .6079), (400, .4864), (600, .4597)])
        self.assertEqual(len([r for r in ROWS if r["exec_s"]]), 30)

    def test_all_dialogue_margins(self):
        for row in select("dual"):
            a, b, c, d, match, cross, margin = (
                float(row[k]) for k in ("s11","s12","s21","s22","matched","cross","margin")
            )
            self.assertAlmostEqual((a+d)/2, match, delta=.000051)
            self.assertAlmostEqual((b+c)/2, cross, delta=.000051)
            self.assertAlmostEqual(match-cross, margin, places=4)
        best, = select("dual", step=200, steps=4)
        self.assertEqual(float(best["margin"]), .3634)

    def test_control(self):
        control, = select("control", step=200)
        self.assertEqual((float(control["full"]), float(control["active"])), (.0530, .0325))


class ArtifactTests(unittest.TestCase):
    def test_figure_pairs(self):
        directory = ROOT / "assets/figures"
        self.assertEqual(len(list(directory.glob("*.svg"))), 4)
        for p in directory.glob("*.svg"):
            _, _, w, h = map(float, ET.parse(p).getroot().attrib["viewBox"].split())
            self.assertAlmostEqual(w/h, 3600/1920)
            with Image.open(p.with_suffix(".png")) as img:
                self.assertEqual(img.size, (3600, 1920))
                for dpi in img.info["dpi"]:
                    self.assertAlmostEqual(dpi, 300, delta=.1)
                img.verify()

    def test_demo_inventory(self):
        directory = ROOT / "assets/demos"
        index = json.loads((directory / "media.json").read_text())
        self.assertEqual(len(index), 8)
        self.assertEqual(sum(k.endswith(".mp4") for k in index), 6)
        for k, item in index.items():
            self.assertEqual(audit.digest(directory / k), item["sha256"])
            self.assertLess(item["bytes"], 2_000_000)
            self.assertIn(item["sha256"], (directory / "DEMO_MANIFEST.md").read_text())

    def test_local_links(self):
        for path in ROOT.rglob("*.md"):
            for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
                if link.startswith(("https://", "mailto:", "#")):
                    continue
                dest = (path.parent / link.split("#")[0]).resolve()
                self.assertTrue(dest.is_file() and dest.is_relative_to(ROOT), link)

    def test_metadata(self):
        card = (ROOT / "MODEL_CARD.md").read_text()
        info = yaml.safe_load(card.split("---", 2)[1])
        self.assertEqual(info["license"], "other")
        self.assertEqual(info["base_model_relation"], "adapter")
        self.assertEqual(info["base_model"], json.loads((ROOT / "HF_RELEASE_MANIFEST.json").read_text())["base"])
        for text in (card, (ROOT / "README.md").read_text()):
            for key in ("MiniMax-H3 Community License", "PI-4", "Singularity V3", audit.SHA, audit.WEIGHT):
                self.assertIn(key, text)

    def test_ignores(self):
        rules = (ROOT / ".gitignore").read_text().splitlines()
        self.assertIn("/hf_staging/", rules)
        self.assertIn("*.safetensors", rules)

    def test_audit(self):
        self.assertEqual(audit.scan(), [])


class AuditTests(unittest.TestCase):
    def test_blocked_examples(self):
        for key, example in [
            ("emoji", chr(0x1f680)), ("private", "vm" + "103"), ("private", "sdp" + "wh8"),
            ("private", "jian" + "ji9"), ("private", chr(0x6784) + chr(0x65b9)),
            ("private", "k" + "p.rldgo.com"), ("private", "LocalVoice" + "Clone"),
            ("address", ".".join(["10", "0", "0", "9"])), ("path", "/Us" + "ers/account/file"),
            ("secret", "hf" + "_" + "w"*28), ("cliche", "game" + "-changer"),
            ("private", "v" + "m%31%30%33")
        ]:
            self.assertIn(key, audit.issues(example))

    def test_manifest_name_allowed(self):
        self.assertFalse(audit.issues("HF_RELEASE_MANIFEST.json"))

    def test_corrupt_weight(self):
        with self.assertRaises(ValueError):
            audit.check_weight(ROOT / "LICENSE")

    def test_tampering_and_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(ROOT / "HF_RELEASE_MANIFEST.json", root)
            shutil.copytree(ROOT / "assets/demos", root / "assets/demos")
            self.assertFalse(audit.scan(root))
            self.assertTrue(audit.scan(root, require_hub=True))
            (root / "assets/demos/dual-lora.mp4").write_bytes(b"altered")
            (root / "large.md").write_bytes(b"x"*2_000_000)
            (root / "extra.mp4").write_bytes(b"unreviewed")
            (root / "extra.safetensors").touch()
            findings = "\n".join(audit.scan(root))
            for part in ("Changed media", "large.md", "extra.mp4", "extra.safetensors"):
                self.assertIn(part, findings)
