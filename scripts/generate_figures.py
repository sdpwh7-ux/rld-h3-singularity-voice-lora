"""Render the four figures directly from the public measurement table."""
import csv
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1] / "assets"
INK, MUTED, LINE = "#142b40", "#475e73", "#d6e0e6"
TEAL, AMBER, BLUE = "#00786f", "#b54a21", "#2e5ca3"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.edgecolor": LINE, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
    "ytick.major.size": 0, "svg.hashsalt": "RLD-H3", "svg.fonttype": "none",
})
with (ROOT / "measurements.csv").open(encoding="utf-8") as stream:
    DATA = list(csv.DictReader(stream))


def rows(kind, **filters):
    return [r for r in DATA if r["kind"] == kind and
            all(r[k] == str(v) for k, v in filters.items())]


def one(kind, **filters):
    record, = rows(kind, **filters)
    return record


def page(n, section, title, note):
    f = plt.figure(figsize=(12, 6.4), facecolor="white")
    f.text(.055, .921, "RLD RESEARCH     /     MINIMAX-H3", weight="bold", size=10, color=TEAL)
    f.text(.945, .921, f"{section}     /     0{n}", ha="right", weight="bold", size=10, color=MUTED)
    f.text(.055, .815, title, weight="bold", size=22)
    rule(f, .115)
    f.text(.055, .055, note, size=10, color=MUTED)
    return f


def rule(f, y):
    f.add_artist(plt.Line2D([.055, .945], [y, y], transform=f.transFigure, color=LINE))


def panel(f, rect, title):
    a = f.add_axes(rect)
    a.set_title(title, loc="left", fontsize=12, color=INK, weight="bold", pad=16)
    a.grid(axis="y", color=LINE, lw=.8)
    a.set_axisbelow(True)
    a.tick_params(pad=7)
    return a


def save(f, name):
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("svg", "png"):
        f.savefig(out / f"{name}.{ext}", dpi=300,
                  metadata={"Date": None, "Creator": "RLD Research"} if ext == "svg"
                  else {"Software": "RLD Research"})
    svg = out / f"{name}.svg"
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    plt.close(f)


def anatomy():
    b = sorted(rows("block"), key=lambda r: int(r["id"]))
    y = [float(r["rel_l2"]) for r in b]
    f = page(1, "WEIGHT ANALYSIS", "The weight difference nearly doubles at block 25",
             "Relative L2 uses official H3 as the denominator. Both half-stack swaps include the official token refiner.")
    a = panel(f, [.103, .232, .425, .435], "A   Relative L2 by block index")
    a.axvspan(24.5, 49.6, color="#eaf6f4")
    a.axvline(24.5, color=TEAL, lw=1, ls="--")
    a.plot(range(len(y)), y, color=TEAL, marker=".", lw=2)
    a.set(xlim=(-.5, 49.6), ylim=(.01, .045), xticks=[0, 10, 20, 25, 30, 40, 49])
    for i, x, h in [(24, 14, .026), (25, 29, .042)]:
        a.annotate(f"{i}   {y[i]:.5f}", (i, y[i]), (x, h), weight="bold",
                   arrowprops=dict(arrowstyle="-", color=MUTED), size=10)
    a = panel(f, [.69, .232, .247, .435], "B   Three-step CAM++")
    data = rows("graft")
    a.grid(False)
    for i, r in enumerate(data):
        score = float(r["full"])
        a.barh(i, score, height=.55, color=TEAL if i == 3 else "#88a3b9")
        a.text(score+.018, i, f"{score:.4f}", va="center", size=10, weight="bold")
    a.set(xlim=(0, .91), xticks=[0, .2, .4, .6, .8], yticks=range(5),
          yticklabels=["Base", "Early half", "Attention", "Late half", "Official"])
    a.invert_yaxis()
    save(f, "fig1_layer_cliff_anatomy")


def checkpoints():
    f = page(2, "CHECKPOINT SELECTION", "Lower development loss did not predict voice match",
             "One development scene and one external voice. The low-rate branch resumes at 200. All renders use three steps at 1.00.")
    a = panel(f, [.106, .235, .355, .435], "A   Development audio MSE   /   lower is better")
    dev = rows("dev", id="ref_1spk-3s")
    x, y = [int(r["step"]) for r in dev], [float(r["audio_mse"]) for r in dev]
    a.plot(x, y, "-o", color=BLUE, lw=2.4)
    a.set(ylim=(.08, .33), xticks=x, xlabel="Training update")
    for i in [0, 2, 5]:
        a.text(x[i]+12, y[i]+.014, f"{y[i]:.4f}", size=10, color=BLUE, weight="bold")
    a = panel(f, [.576, .235, .355, .435], "B   External CAM++   /   higher is better")
    for label, color in [("main", TEAL), ("polish", AMBER)]:
        sub = rows("single", id=label, steps=3, strength=1.0)
        if label == "polish":
            sub.insert(0, rows("single", id="main", step=200, steps=3, strength=1.0)[0])
        x, y = [int(r["step"]) for r in sub], [float(r["full"]) for r in sub]
        a.plot(x, y, "-o", lw=2.4, color=color, label="Main" if label == "main" else "Low rate")
        for i, (u, v) in enumerate(zip(x, y)):
            if label == "main" or i:
                a.text(u + (10 if label == "polish" else (37 if u == 400 else 0)), v + (.012 if label == "main" else -.005),
                       f"{v:.4f}", ha="center" if label == "main" else "left", color=color, weight="bold", size=10)
    a.legend(frameon=False, loc="upper right", fontsize=10)
    a.set(xlim=(155, 645), ylim=(.425, .66), xticks=[200, 300, 400, 500, 600], xlabel="Training update")
    save(f, "fig2_step_ablation_and_loss")


def voices():
    f = page(3, "SPEAKER EVALUATION", "Voice match and separation measure different effects",
             "Left, full-clip cosine at three steps and strength 1.00. Right, matched minus crossed cosine for one alternating dialogue.")
    a = panel(f, [.136, .232, .334, .43], "A   Single-speaker CAM++")
    a.grid(False)
    for j, (k, color, name) in enumerate([("base", "#7691a6", "Base"), ("main", TEAL, "LoRA"), ("official", AMBER, "Official")]):
        for i, kind in enumerate(["single", "male", "female"]):
            r = one(kind, id=k, **({"step": 200, "steps": 3, "strength": 1.0} if k == "main" else {}))
            val = float(r["full"])
            h = 2-i+.24*(1-j)
            a.barh(h, val, height=.19, color=color, label=name if i == 0 else None)
            a.text(val+.02, h, f"{val:.4f}", va="center", size=9.5)
    a.set(yticks=[2, 1, 0], yticklabels=["Selection", "Café M", "Café F"], xlim=(0, 1.12), xticks=[0, .25, .5, .75, 1])
    a.legend(loc="upper center", bbox_to_anchor=(.46, -.135), ncol=3, frameon=False, fontsize=9)
    a = panel(f, [.637, .232, .30, .43], "B   Two-speaker margin")
    a.grid(axis="y", visible=False)
    a.grid(axis="x", color=LINE)
    sub = [one("dual", id=k) for k in ["base", "official"]] + rows("dual", step=200)
    for i, r in enumerate(sub):
        v = float(r["margin"])
        color = TEAL if i == 4 else MUTED
        a.hlines(i, .30, v, color=color, lw=2)
        a.scatter(v, i, color=color, s=60)
        a.text(v+.003, i, f"+{v:.4f}", va="center", color=color, weight="bold", size=10)
    a.set(xlim=(.30, .391), ylim=(4.55, -.55), yticks=range(5), xticks=[.30, .32, .34, .36, .38],
          yticklabels=["Base  ·  3", "Official  ·  3", "3  ×  1.00", "3  ×  1.15", "4  ×  1.00"])
    a.set_xlabel("Margin   /   expanded scale", labelpad=8)
    save(f, "fig3_single_and_dual_speaker_campp")


def wiring():
    p = one("patch")
    size = int(one("weight")["bytes"]) / 2**20
    f = page(4, "INFERENCE", "Load PI-4 before the voice adapter",
             "Individual B200 executions, including different cache states. These observations cannot isolate the cost of the LoRA.")
    for i, (title, subtitle) in enumerate([
            ("Singularity V3", "UNETLoader"), ("PI-4", "Load LakonLab Adapter"),
            ("Voice LoRA", "LoraLoaderModelOnly"), ("Shift + Spark", "Guider and scheduler")]):
        x = .055+i*.232
        color = "white" if i == 2 else INK
        f.add_artist(Rectangle((x, .574), .194, .158, transform=f.transFigure,
                               color=TEAL if i == 2 else "#eaf0f5"))
        f.text(x+.097, .659, title, ha="center", color=color, weight="bold", size=13)
        f.text(x+.097, .609, subtitle, ha="center", color=color, size=10)
        if i < 3:
            f.text(x+.213, .643, "→", ha="center", color=TEAL, size=18)
    f.text(.055, .49, f'{p["retained"]}/{p["matched"]} targets present     ·     {p["at_risk"]} at risk in reverse order     ·     {size:.2f} MiB on disk',
           size=13, weight="bold", color=TEAL)
    rule(f, .443)
    table = [["B200  /  execution", "Frames", "Steps", "Strength", "Time", "Peak GB"]]
    for name, kind, n, strength in [("Single", "single", 3, 1.15), ("Dialogue", "dual", 3, 1.0), ("Dialogue", "dual", 4, 1.0)]:
        r = one(kind, step=200, steps=n, strength=strength, id="main")
        table.append([name, "124" if kind == "single" else "158", str(n), f"{strength:.2f}",
                      r["exec_s"] + " s", f'{float(r["peak_gb"]):.2f}'])
    for i, row in enumerate(table):
        for j, label in enumerate(row):
            f.text([.055, .38, .50, .65, .80, .94][j], .38-i*.073, label, ha="right" if j else "left",
                   color=MUTED if not i else INK, weight="bold" if not i else "normal", size=11)
    save(f, "fig4_post_pi4_wiring_and_overhead")


if __name__ == "__main__":
    anatomy()
    checkpoints()
    voices()
    wiring()
