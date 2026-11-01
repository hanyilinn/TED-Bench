"""Rebuild the editable IEEE-width EEG denoising benchmark overview.

Uses the research-skills figures plugin (svg-primitives Canvas/Arrow and
scientific-figure export) from the complete local source checkout. All marks
are editable SVG text and geometry; waveform traces are schematic.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import drawsvg as dw
from PIL import Image, ImageFont
from svgpathtools import Line, Path as SvgPath


HERE = Path(__file__).resolve().parent
SKILLS = HERE / "research-skills-source" / "plugins" / "figures"
sys.path.insert(0, str(SKILLS / "skills" / "svg-primitives" / "scripts"))
sys.path.insert(0, str(SKILLS / "skills" / "scientific-figure" / "scripts"))
from svg_primitives import Arrow, Canvas  # noqa: E402
from export import export  # noqa: E402


W, H = 182.0, 123.0  # IEEE two-column width: 7.16 in ≈ 181.86 mm
MM_PER_PT = 25.4 / 72.0
FONT = "Times New Roman, Times, serif"
FONT_REGULAR = Path("C:/Windows/Fonts/times.ttf")
FONT_BOLD = Path("C:/Windows/Fonts/timesbd.ttf")

BLACK = "#000000"
INK = "#242424"
MID = "#585858"
PALE = "#B8B8B8"
LIGHT = "#E5E5E5"
WHITE = "#FFFFFF"
BLUE = "#0072B2"       # Okabe–Ito
VERMILION = "#D55E00"  # Okabe–Ito
GREEN = "#009E73"      # Okabe–Ito


@dataclass(frozen=True)
class RectGeom:
    x: float
    y: float
    w: float
    h: float

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def anchor_point(self, side: str) -> complex:
        return {
            "N": complex(self.cx, self.y),
            "S": complex(self.cx, self.y + self.h),
            "E": complex(self.x + self.w, self.cy),
            "W": complex(self.x, self.cy),
        }[side]

    def outline_path(self) -> SvgPath:
        tl = complex(self.x, self.y)
        tr = complex(self.x + self.w, self.y)
        br = complex(self.x + self.w, self.y + self.h)
        bl = complex(self.x, self.y + self.h)
        return SvgPath(Line(tl, tr), Line(tr, br), Line(br, bl), Line(bl, tl))


def font_width_mm(s: str, pt: float, bold: bool = False) -> float:
    f = ImageFont.truetype(str(FONT_BOLD if bold else FONT_REGULAR), 1000)
    return f.getlength(s) * pt * MM_PER_PT / 1000.0


class FigureBuilder:
    def __init__(self) -> None:
        self.c = Canvas(W, H, background=WHITE)
        self.c.layer("connectors")
        self.c.layer("panels")
        self.c.layer("details")
        self.c.layer("labels")
        self.text_records: list[dict] = []

    def line(self, x1: float, y1: float, x2: float, y2: float,
             color: str = MID, width: float = 0.22, dash: str | None = None,
             layer: str = "details") -> None:
        kw = {"stroke": color, "stroke_width": width}
        if dash:
            kw["stroke_dasharray"] = dash
        self.c.layer(layer).add(dw.Line(x1, y1, x2, y2, **kw))

    def rect(self, x: float, y: float, w: float, h: float, *,
             stroke: str = INK, fill: str = WHITE, width: float = 0.24,
             layer: str = "details", id_: str | None = None) -> None:
        kw = {"stroke": stroke, "fill": fill, "stroke_width": width}
        if id_:
            kw["id"] = id_
        self.c.layer(layer).add(dw.Rectangle(x, y, w, h, **kw))

    def circle(self, x: float, y: float, r: float, *, fill: str = WHITE,
               stroke: str = INK, width: float = 0.2) -> None:
        self.c.layer("details").add(dw.Circle(x, y, r, fill=fill, stroke=stroke,
                                               stroke_width=width))

    def text(self, s: str, x: float, y: float, *, pt: float = 8.3,
             bold: bool = False, color: str = INK, anchor: str = "start",
             bounds: tuple[float, float] | None = None) -> None:
        if pt < 8.0:
            raise ValueError(f"Text below 8 pt: {s!r}: {pt}")
        width = font_width_mm(s, pt, bold)
        left = x if anchor == "start" else x - width / 2 if anchor == "middle" else x - width
        right = left + width
        if bounds and (left < bounds[0] - 0.15 or right > bounds[1] + 0.15):
            raise ValueError(f"Text overflows {bounds}: {s!r}, [{left:.2f}, {right:.2f}]")
        self.c.layer("labels").add(dw.Text(
            s, x=x, y=y, font_size=pt * MM_PER_PT, font_family=FONT,
            font_weight="bold" if bold else "normal", fill=color,
            text_anchor=anchor,
        ))
        self.text_records.append({"text": s, "pt": pt, "left_mm": round(left, 2),
                                  "right_mm": round(right, 2), "baseline_mm": y})

    def panel(self, letter: str, title: str, box: RectGeom) -> None:
        self.rect(box.x, box.y, box.w, box.h, stroke=INK, width=0.28,
                  layer="panels", id_=f"panel-{letter.lower()}")
        self.text(letter, box.x + 2.0, box.y + 6.3, pt=10.6, bold=True,
                  bounds=(box.x + 1, box.x + box.w - 1))
        self.text(title, box.x + 8.0, box.y + 6.3, pt=9.4, bold=True,
                  bounds=(box.x + 1, box.x + box.w - 1))
        self.line(box.x + 1.8, box.y + 8.4, box.x + box.w - 1.8,
                  box.y + 8.4, color=INK, width=0.25)

    def path(self, d: str, *, color: str = INK, width: float = 0.25,
             dash: str | None = None, fill: str = "none") -> None:
        p = dw.Path(stroke=color, stroke_width=width, fill=fill)
        p.args["d"] = d
        if dash:
            p.args["stroke-dasharray"] = dash
        self.c.layer("details").add(p)

    def wave(self, x1: float, x2: float, y: float, *, kind: str,
             color: str = MID, amp: float = 1.4, width: float = 0.27) -> None:
        pts: list[float] = []
        for i in range(90):
            t = i / 89
            if kind == "eeg":
                v = 0.48 * math.sin(2 * math.pi * 9 * t) + 0.25 * math.sin(2 * math.pi * 17 * t + .7)
                v += 0.45 * math.exp(-((t - .63) / .05) ** 2) * math.sin(2 * math.pi * 31 * t)
            elif kind == "eog":
                v = 0.9 * math.exp(-((t - .45) / .15) ** 2) - .3 * math.exp(-((t - .72) / .1) ** 2)
            elif kind == "emg":
                v = (math.sin(2 * math.pi * 25 * t) + .35 * math.sin(2 * math.pi * 37 * t))
                v *= math.exp(-((t - .52) / .23) ** 4)
            elif kind == "ecg":
                v = -.18 * math.exp(-((t - .38) / .028) ** 2) + 1.2 * math.exp(-((t - .42) / .012) ** 2)
                v -= .3 * math.exp(-((t - .46) / .022) ** 2)
            elif kind == "motion":
                v = .55 * (math.tanh((t - .28) * 55) - math.tanh((t - .7) * 55))
            else:
                raise ValueError(kind)
            pts.extend((x1 + (x2 - x1) * t, y - amp * v))
        self.c.layer("details").add(dw.Lines(*pts, stroke=color,
                                              stroke_width=width, fill="none"))


def denoiser_glyph(f: FigureBuilder, i: int, x: float, y: float) -> None:
    """Schematic structures only: encoder/decoder, multiscale, conv, residual, attention."""
    f.line(x, y, x + 3, y, width=.2)
    if i == 1:  # convolutional encoder and decoder
        for j, h in enumerate((3.4, 2.7, 2.1, 2.7, 3.4)):
            f.rect(x + 3 + 4.0 * j, y - h / 2, 2.5, h, stroke=MID, width=.18)
            if j < 4:
                f.line(x + 5.5 + 4.0 * j, y, x + 7.0 + 4.0 * j, y, width=.18)
    elif i == 2:  # parallel temporal scales
        f.circle(x + 3, y, .35, fill=INK, width=.1)
        for dy, bw in ((-1.45, 4.1), (1.45, 6.0)):
            f.path(f"M {x+3:.2f} {y:.2f} L {x+5:.2f} {y+dy:.2f} L {x+20:.2f} {y+dy:.2f} L {x+22:.2f} {y:.2f}", width=.17)
            f.rect(x + 8, y + dy - .7, bw, 1.4, stroke=MID, width=.17)
        f.circle(x + 22, y, .35, fill=INK, width=.1)
    elif i == 3:  # compact convolutional stack
        for j in range(3):
            f.rect(x + 5 + j * 6.0, y - 1.65, 4.1, 3.3, stroke=MID, width=.18)
            if j < 2:
                f.line(x + 9.1 + j * 6.0, y, x + 11 + j * 6.0, y, width=.18)
    elif i == 4:  # residual block
        f.rect(x + 5, y - 1.65, 4.4, 3.3, stroke=MID, width=.18)
        f.rect(x + 12, y - 1.65, 4.4, 3.3, stroke=MID, width=.18)
        f.line(x + 9.4, y, x + 12, y, width=.18)
        f.path(f"M {x+3:.2f} {y:.2f} L {x+3:.2f} {y-3.1:.2f} L {x+18:.2f} {y-3.1:.2f} L {x+18:.2f} {y:.2f}", width=.18)
        f.circle(x + 18, y, .55, fill=WHITE, width=.18)
    elif i == 5:  # convolution + attention
        f.rect(x + 5, y - 1.65, 4.4, 3.3, stroke=MID, width=.18)
        f.line(x + 9.4, y, x + 12, y, width=.18)
        f.rect(x + 12, y - 2.05, 7.0, 4.1, stroke=MID, width=.18)
        for dx, dy in ((1.6, -1), (3.5, -1), (5.4, -1), (1.6, .9), (3.5, .9), (5.4, .9)):
            f.circle(x + 12 + dx, y + dy, .22, fill=INK, stroke=INK, width=.1)
    f.line(x + 23, y, x + 25, y, width=.2)


def decoder_glyph(f: FigureBuilder, task: str, x: float, y: float, color: str) -> None:
    if task == "mi":
        f.rect(x, y - 1.5, 3.1, 3.0, stroke=color, width=.18)
        f.line(x + 3.1, y, x + 5, y, color=color, width=.18)
        for dy in (-1.2, 1.2):
            f.rect(x + 5, y + dy - .65, 3.0, 1.3, stroke=color, width=.18)
            f.line(x + 8, y + dy, x + 11, y, color=color, width=.18)
        f.rect(x + 11, y - 1.5, 3.1, 3.0, stroke=color, width=.18)
    elif task == "emotion":
        nodes = [(x + 1, y), (x + 5, y - 1.7), (x + 5, y + 1.7), (x + 9, y)]
        for a, b in ((0, 1), (0, 2), (1, 3), (2, 3), (1, 2)):
            f.line(*nodes[a], *nodes[b], color=color, width=.17)
        for px, py in nodes:
            f.circle(px, py, .45, fill=WHITE, stroke=color, width=.18)
        f.line(x + 9.4, y, x + 11, y, color=color, width=.17)
        f.rect(x + 11, y - 1.5, 3, 3, stroke=color, width=.18)
    else:  # sleep: convolution + temporal attention
        f.rect(x, y - 1.5, 3.3, 3, stroke=color, width=.18)
        f.line(x + 3.3, y, x + 5, y, color=color, width=.17)
        for j in range(3):
            f.circle(x + 6.3 + j * 2.1, y, .45, fill=WHITE, stroke=color, width=.17)
        f.path(f"M {x+6.1:.2f} {y-1.6:.2f} Q {x+8.4:.2f} {y-3.1:.2f} {x+10.8:.2f} {y-1.6:.2f}",
               color=color, width=.17)
        f.line(x + 11.2, y, x + 14, y, color=color, width=.17)


def build() -> FigureBuilder:
    f = FigureBuilder()
    A = RectGeom(2, 4, 41, 56)
    B = RectGeom(47, 4, 41, 56)
    C = RectGeom(92, 4, 41, 56)
    D = RectGeom(137, 4, 43, 56)
    E = RectGeom(2, 64, 131, 57)
    F = RectGeom(137, 64, 43, 57)

    for src, dst in ((A, B), (B, C), (C, D)):
        f.c.layer("connectors").add(Arrow.connect(src, dst, stroke=INK, stroke_width=.33))
    f.c.layer("connectors").add(Arrow.connect(D, F, src_side="S", dst_side="N",
                                              stroke=INK, stroke_width=.33))
    # Optional P2 deployment route: polluted test EEG can enter its decoder
    # directly; the dashed route bypasses the denoiser panel.
    bypass = dw.Path(stroke=MID, stroke_width=.22, fill="none")
    bypass.args["d"] = "M 67.5 60 L 67.5 62 L 145 62 L 145 60"
    bypass.args["stroke-dasharray"] = "1.2,0.8"
    bypass.args["marker-end"] = "url(#arrow-242424)"
    f.c.layer("connectors").add(bypass)

    for letter, title, box in (("A", "Task EEG", A), ("B", "Controlled injection", B),
                               ("C", "Denoising", C), ("D", "Task decoding", D),
                               ("E", "Training–deployment protocols", E),
                               ("F", "Evaluation", F)):
        f.panel(letter, title, box)

    # A: task data once, with schematic trace clearly identified.
    task_rows = [
        ("Motor imagery", "BCIC-IV-2a · OpenBMI", BLUE, 19.7),
        ("Emotion recognition", "SEED · SEED-IV · DEAP", VERMILION, 31.4),
        ("Sleep staging", "MASS-SS3 · Sleep-EDF-78", GREEN, 43.1),
    ]
    for name, datasets, color, y in task_rows:
        f.line(5.0, y - 4.1, 5.0, y + 4.1, color=color, width=.65)
        f.text(name, 7.4, y, pt=9.0, bold=True, bounds=(4, 41))
        f.text(datasets, 7.4, y + 4.2, pt=8.0, bounds=(4, 41))
    f.line(4.5, 49.2, 40.5, 49.2, color=LIGHT)
    f.wave(5.5, 39.0, 53.3, kind="eeg", color=INK, amp=1.5)
    f.text("schematic EEG", 5.5, 58.2, pt=8.0, bounds=(4, 41))

    # B: controlled, paired artifact construction. Traces are schematic.
    for name, kind, y in (("EOG", "eog", 19.3), ("EMG", "emg", 27.3),
                          ("ECG", "ecg", 35.3), ("Motion", "motion", 43.3)):
        f.text(name, 49.2, y + .7, pt=8.8, bold=True, bounds=(48, 87))
        f.wave(66.0, 85.4, y, kind=kind, color=MID, amp=1.65)
        f.line(48.8, y + 3.8, 86.2, y + 3.8, color=LIGHT, width=.17)
    f.text("SNR  −5 / 0 / +5 dB", 49.2, 52.8, pt=8.5, bold=True, bounds=(48, 87))
    f.text("P2 may bypass denoising", 49.2, 57.1, pt=8.0, bounds=(48, 87))

    # C: only evaluated denoiser families; no model names in the graphic.
    for i, y in enumerate((19.3, 26.4, 33.5, 40.6, 47.7), 1):
        f.text(f"D{i}", 94.1, y + .9, pt=8.8, bold=True, bounds=(93, 131))
        denoiser_glyph(f, i, 101.5, y)
    f.line(94.0, 51.8, 131.0, 51.8, color=LIGHT)
    f.text("MI + sleep: D1–D5", 94.0, 55.3, pt=8.0, bounds=(93, 131))
    f.text("Emotion: partial grids", 94.0, 58.6, pt=8.0, bounds=(93, 131))

    # D: separately trained task decoders, with compact structure motifs.
    for name, detail, key, color, y in (
        ("Motor imagery", "temporal / spatial conv", "mi", BLUE, 19.4),
        ("Emotion", "DE graph / waveform conv", "emotion", VERMILION, 33.6),
        ("Sleep staging", "conv / temporal attention", "sleep", GREEN, 47.8),
    ):
        f.line(139.5, y - 4.4, 139.5, y + 4.0, color=color, width=.6)
        f.text(name, 141.5, y - .3, pt=8.9, bold=True, bounds=(139, 178))
        f.text(detail, 141.5, y + 3.6, pt=8.0, bounds=(139, 178))
        decoder_glyph(f, key, 164.0, y - 1.2, color)
    f.text("Distinct weights by task", 140.0, 57.6, pt=8.0, bounds=(139, 178))

    # E: training and test paths are deliberately separated by the horizontal rule.
    columns = [
        (4.0, "P1  Frozen-clean", "Clean → g1", "Noisy → g1", "D(noisy) → g1", "paired"),
        (47.0, "P2  Noise-augmented", "Clean + noisy → g2", "Noisy → g2", "D(noisy) → g2", "optional"),
        (90.0, "P3  Denoiser-aware", "D(noisy) → g3", "D(noisy) → g3", "g3 per denoiser", "adapted"),
    ]
    for idx, (x, name, train, test1, test2, tag) in enumerate(columns):
        if idx:
            f.line(x - 2.4, 75.2, x - 2.4, 105.3, color=PALE, width=.18)
        f.text(name, x, 78.2, pt=8.8, bold=True, bounds=(x, x + 39.3))
        f.text("TRAIN", x, 84.1, pt=8.0, bold=True, color=MID, bounds=(x, x + 39.3))
        f.text(train, x + 11.3, 84.1, pt=8.0, bounds=(x, x + 39.3))
        f.line(x, 87.1, x + 39.0, 87.1, color=PALE, width=.2)
        f.text("TEST", x, 93.1, pt=8.0, bold=True, color=MID, bounds=(x, x + 39.3))
        f.text(test1, x + 9.1, 93.1, pt=8.0, bounds=(x, x + 39.3))
        f.text(test2, x + 9.1, 100.1, pt=8.0, bounds=(x, x + 39.3))
        if tag == "optional":
            f.line(x + 8.8, 102.0, x + 38.7, 102.0, color=MID, width=.18, dash="1.0,0.8")
            f.text("incremental test", x + 9.1, 105.2, pt=8.0,
                   color=MID, bounds=(x, x + 39.3))
        elif tag == "adapted":
            f.text("separate fit", x + 9.1, 105.2, pt=8.0,
                   color=MID, bounds=(x, x + 39.3))
    f.line(4, 108.2, 131, 108.2, color=INK, width=.23)
    f.text("Matched held-out trials, labels, splits and artifact instances within each comparison.",
           4.1, 112.5, pt=8.1, bounds=(4, 131))
    f.text("Splits vary: MI cross-session / zero-cal.; sleep subject-wise / cross-night; emotion held-out sessions / trials.",
           4.1, 117.4, pt=8.0, bounds=(4, 131))

    # F: metrics and anchor differences, not fabricated performance bars.
    f.text("Signal quality", 140.0, 79.2, pt=9.0, bold=True, bounds=(139, 178))
    f.text("CC · RRMSE · ΔSNR", 140.0, 83.8, pt=8.3, bounds=(139, 178))
    f.text("Band-power error", 140.0, 88.1, pt=8.3, bounds=(139, 178))
    f.line(139.5, 90.3, 177.7, 90.3, color=LIGHT)
    f.text("Downstream task", 140.0, 94.7, pt=9.0, bold=True, bounds=(139, 178))
    f.text("MI: balanced accuracy", 140.0, 99.0, pt=8.1, bounds=(139, 178))
    f.text("Emotion / sleep: macro-F1", 140.0, 103.0, pt=8.1, bounds=(139, 178))
    f.line(139.5, 105.0, 177.7, 105.0, color=LIGHT)
    f.text("Task-loss recovery", 140.0, 109.4, pt=9.0, bold=True, bounds=(139, 178))
    f.text("Loss = Mclean − Mnoisy", 140.0, 113.8, pt=8.1, bounds=(139, 178))
    f.text("Gain = Mprocessed − Mnoisy", 140.0, 118.0, pt=8.1, bounds=(139, 178))

    return f


def main() -> None:
    if not FONT_REGULAR.is_file() or not FONT_BOLD.is_file():
        raise RuntimeError("Windows Times New Roman fonts are required for verified text fit")
    if not SKILLS.is_dir():
        raise RuntimeError("Clone neuromechanist/research-skills to research-skills-source first")
    f = build()
    svg = HERE / "benchmark_overview.svg"
    f.c.save(svg, validate="off")  # independent figure-qa performs full SVG checks
    pdf = HERE / "benchmark_overview.pdf"
    png = HERE / "benchmark_overview.png"
    export(svg, pdf, dpi=600)
    export(svg, png, dpi=600)
    raster = Image.open(png).convert("RGBA")
    white = Image.new("RGBA", raster.size, (255, 255, 255, 255))
    Image.alpha_composite(white, raster).convert("RGB").save(png, dpi=(600, 600))
    qa_dir = HERE / "benchmark_overview_qa"
    qa_dir.mkdir(exist_ok=True)
    import cairosvg
    from io import BytesIO
    preview_bytes = cairosvg.svg2png(url=str(svg), dpi=300)
    preview_rgba = Image.open(BytesIO(preview_bytes)).convert("RGBA")
    preview_white = Image.new("RGBA", preview_rgba.size, (255, 255, 255, 255))
    preview = Image.alpha_composite(preview_white, preview_rgba).convert("RGB")
    preview.save(qa_dir / "actual_size_300dpi.png", dpi=(300, 300))
    preview.convert("L").save(qa_dir / "grayscale_300dpi.png", dpi=(300, 300))
    (qa_dir / "text_layout.json").write_text(
        json.dumps({"width_mm": W, "height_mm": H, "min_pt": min(r["pt"] for r in f.text_records),
                    "labels": f.text_records}, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, command in (
        ("svg_qa.json", [sys.executable, str(SKILLS / "agents" / "figure-qa-scripts" / "check_svg.py"),
                         str(svg), "--journal", "generic", "--palette",
                         str(HERE / "benchmark_overview_theme.json"), "--json"]),
        ("raster_qa.json", [sys.executable, str(SKILLS / "agents" / "figure-qa-scripts" / "check_raster.py"),
                            str(png), "--journal", "generic", "--width-mm", str(W),
                            "--palette", str(HERE / "benchmark_overview_theme.json"), "--json"]),
    ):
        checked = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        (qa_dir / name).write_text(checked.stdout, encoding="utf-8")
        if checked.returncode:
            raise RuntimeError(f"{name} failed: {checked.stderr}\n{checked.stdout[:1200]}")
    print(f"Wrote {svg}, {pdf}, {png} and {qa_dir}")


if __name__ == "__main__":
    main()
