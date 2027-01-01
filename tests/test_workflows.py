import json
from pathlib import Path
import unittest

from scripts.audit_sanitize import WEIGHT
from scripts.verify_workflow_order import verify

ROOT = Path(__file__).resolve().parents[1]


def load(name="single"):
    return json.loads((ROOT / "workflows" / (name + ".json")).read_text())


class WorkflowTests(unittest.TestCase):
    def test_presets(self):
        for name, steps, strength, length, scale in (
            ("single", 3, 1.15, 124, 1/3), ("dual", 4, 1.00, 158, .5)
        ):
            graph = load(name)
            verify(graph)
            data = {k: n["inputs"] for k, n in graph.items()}
            self.assertEqual(data["lora"]["lora_name"], WEIGHT)
            self.assertEqual(data["lora"]["strength_model"], strength)
            self.assertEqual(data["sigmas"]["steps"], steps)
            self.assertAlmostEqual(data["sigmas"]["final_step_size_scale"], scale)
            self.assertEqual(data["cond"]["length"], length)
            self.assertEqual((data["cond"]["width"], data["cond"]["height"]), (704, 1248))
            self.assertEqual(data["noise"]["noise_seed"], 20261231)
            self.assertEqual(data["video"]["fps"], 24)
            self.assertEqual(data["spark"]["selection.keep_percent"], 20)
            self.assertEqual(data["euler"]["sampler_name"], "euler")

    def test_order_independent_of_serialization(self):
        verify(dict(reversed(list(load().items()))))

    def test_order_independent_of_node_names(self):
        graph = load()
        graph["7"] = graph.pop("pi4")
        graph["lora"]["inputs"]["model"] = ["7", 0]
        verify(graph)

    def test_swapped_loaders(self):
        g = load()
        for key, parent in (("lora", "unet"), ("pi4", "lora"), ("shift", "pi4")):
            g[key]["inputs"]["model"] = [parent, 0]
        with self.assertRaises(ValueError):
            verify(g)

    def test_reject_bypass_in_each_branch(self):
        for key in ("shift", "spark", "sigmas", "guider"):
            g = load()
            g[key]["inputs"]["model"] = ["pi4", 0]
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify(g)

    def test_reject_bad_link(self):
        for link in (["pi4", 1], ["pi4", False], ["missing", 0], ["lora", 0], [], "pi4"):
            g = load()
            g["lora"]["inputs"]["model"] = link
            with self.subTest(link=link), self.assertRaises(ValueError):
                verify(g)

    def test_reject_disconnected_output(self):
        g = load()
        g["video"]["inputs"].pop("audio")
        with self.assertRaises(ValueError):
            verify(g)

    def test_reject_duplicate_or_disabled_loader(self):
        g = load()
        g["copy"] = g["lora"]
        with self.assertRaises(ValueError):
            verify(g)
        for value in (0, -1, "1", True):
            g = load()
            g["lora"]["inputs"]["strength_model"] = value
            with self.assertRaises(ValueError):
                verify(g)

    def test_inputs_match_numbered_subjects(self):
        for name, count in (("single", 1), ("dual", 2)):
            g = load(name)
            cond = g["cond"]["inputs"]
            self.assertEqual(sum(n["class_type"] == "LoadAudio" for n in g.values()), count)
            for i in range(count):
                self.assertEqual(cond[f"ref_audios.ref_audio_{i}"], [f"ra{i}", 0])
                self.assertEqual(cond[f"ref_images.ref_image_{i}"], [f"img{i}", 0])
                self.assertEqual(g[f"ra{i}"]["inputs"]["audio"], f"voice-{i+1}.wav")
                self.assertTrue((ROOT / "assets/demos" / g[f"img{i}"]["inputs"]["image"]).is_file())
                for tag in ("Subject", "Audio", "Picture"):
                    self.assertIn(f"<{tag} {i+1}>", cond["prompt"])
