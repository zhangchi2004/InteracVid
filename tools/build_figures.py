#!/usr/bin/env python3
"""Rasterize the paper's figures and write web-sized WebP versions.

PDF figures go through Ghostscript; PNG figures are read directly. Every output
lands in static/figures/. Run after any figure changes in the LaTeX source.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image

PAPER = Path.home() / "nips_rebuttal/paper/figures"
OUT = Path(__file__).resolve().parent.parent / "static/figures"
TMP = Path("/tmp/ivfig")

# name -> (source file, rasterization dpi for PDFs, output width, also emit jpeg)
FIGURES = {
    "teaser":        ("teaser.pdf",             200, 1800, True),
    "pipeline":      ("pipeline.pdf",           200, 1800, False),
    "qualitative":   ("qwen-stage1.pdf",        170, 1600, False),
    "single_stage":  ("singel-stage.pdf",       170, 1500, False),
    "demo_oracle":   ("demo.pdf",               170, 1500, False),
    "demo_compare1": ("demo1.pdf",              150, 1400, False),
    "demo_compare2": ("demo2.pdf",              150, 1400, False),
    "query_length":  ("fig4_query_length.pdf",  300,  900, False),
    "duration":      ("duration.png",             0, 1200, False),
    "class_pie":     ("class_pie.png",            0, 1400, False),
    "caption_length": ("caption_length.png",      0,  760, False),
    "human_count":   ("human_count.png",          0, 1100, False),
    "semantics":     ("stat.png",                 0, 1800, False),
}


def rasterize(src: Path, dpi: int, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gs", "-dNOPAUSE", "-dBATCH", "-dQUIET", "-sDEVICE=png16m", f"-r{dpi}",
         "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
         f"-sOutputFile={dest}", str(src)],
        check=True, capture_output=True,
    )
    return dest


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, (fname, dpi, width, want_jpeg) in FIGURES.items():
        src = PAPER / fname
        if not src.exists():
            print(f"  MISSING {src}", file=sys.stderr)
            continue
        raw = rasterize(src, dpi, TMP / f"{name}.png") if src.suffix == ".pdf" else src
        im = Image.open(raw)
        # Flatten transparency onto white so JPEG/WebP never show black fringes.
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, "white")
            bg.paste(im, mask=im.split()[-1])
            im = bg
        else:
            im = im.convert("RGB")
        if im.width > width:
            im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        webp = OUT / f"{name}.webp"
        im.save(webp, "WEBP", quality=86, method=6)
        total += webp.stat().st_size
        line = f"  {name:15s} {im.width}x{im.height}  webp {webp.stat().st_size / 1024:6.0f} KB"
        if want_jpeg:
            jpg = OUT / f"{name}.jpg"
            im.save(jpg, "JPEG", quality=88, optimize=True, progressive=True)
            total += jpg.stat().st_size
            line += f"  jpg {jpg.stat().st_size / 1024:6.0f} KB"
        print(line)
    print(f"\n{total / 1e6:.2f} MB of figures in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
