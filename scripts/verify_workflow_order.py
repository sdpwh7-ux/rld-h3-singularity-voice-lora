"""Check a ComfyUI API graph by connection, independent of JSON order."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ("UNETLoader", "Load LakonLab Adapter", "LoraLoaderModelOnly",
         "MiniMaxH3SigmaShift", "BlockSparseAttention")
SCHEDULER = "pi-Flow Scheduler"


def verify(graph):
    if not isinstance(graph, dict) or not graph:
        raise ValueError("Expected an API prompt object")
    by_type = {}
    for key, node in graph.items():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            raise ValueError("Expected API nodes with inputs")
        kind = node.get("class_type")
        if not isinstance(kind, str):
            raise ValueError("Missing node class")
        by_type.setdefault(kind, []).append(key)
        for value in node["inputs"].values():
            if isinstance(value, list) and (
                len(value) != 2 or not isinstance(value[0], str) or value[0] not in graph
                or type(value[1]) is not int or value[1] < 0
            ):
                raise ValueError(f"Invalid input link at {key}")

    def unique(kind):
        ids = by_type.get(kind, [])
        if len(ids) != 1:
            raise ValueError(f"Expected exactly one {kind}")
        return ids[0]

    def inputs(kind):
        return graph[unique(kind)]["inputs"]

    def edge(source, target, port="model", slot=0):
        if inputs(target).get(port) != [unique(source), slot]:
            raise ValueError(f"Connect {source}[{slot}] directly to {target}.{port}")

    for src, dst in zip(CHAIN, CHAIN[1:]):
        edge(src, dst)
    if inputs(CHAIN[1]).get("adapter_name") != "pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors":
        raise ValueError("Expected PI-4 DWD")
    if inputs(CHAIN[1]).get("adapter_strength") != 1:
        raise ValueError("Expected PI-4 strength 1.00")
    strength = inputs(CHAIN[2]).get("strength_model")
    if type(strength) not in (float, int) or not 0 < strength < float("inf"):
        raise ValueError("Voice adapter is disabled or invalid")
    sampler = "SamplerCustomAdvanced"
    for target, port in [("BasicGuider", "guider"), (SCHEDULER, "sigmas")]:
        edge(CHAIN[-1], target)
        edge(target, sampler, port)
    cond = "MiniMaxH3ReferenceToVideo"
    edge(cond, "BasicGuider", "conditioning")
    edge(cond, sampler, "latent_image", 1)
    for decoder, port in [("DWD Decode", "images"), ("VAEDecodeAudio", "audio")]:
        edge(sampler, decoder, "samples")
        edge(decoder, "CreateVideo", port)
    edge("CreateVideo", "SaveVideo", "video")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    for path in args.files or [ROOT / "workflows" / f"{k}.json" for k in ("single", "dual")]:
        try:
            verify(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as exc:
            parser.error(f"{path.name} failed. {exc}")
        print(f"{path.name} PASS  PI-4 → voice LoRA → both sampling branches")


if __name__ == "__main__":
    main()
