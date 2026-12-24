"""Remove the legend's border rectangle from a PSPP 2.1.3 chart SVG, and change nothing else.

PSPP's Windows build sizes the legend box with a narrower font than the one it draws with, so the longest legend names
run over the box's right edge. This script deletes only that border: the unfilled closed rectangle that lies to the right
of the plot frame. Bars, points, axes, text and colours are PSPP's own output.

Usage: python remove_legend_frame.py in.svg out.svg
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

RECT = re.compile(r'<path fill="none"[^>]*d="M (?P<x>[\d.]+) (?P<y>[\d.]+) L [\d. ]+ L [\d. ]+ L [\d. ]+ Z[^"]*"[^>]*/>\n?')


def main(src: str, dst: str) -> None:
    svg = Path(src).read_text(encoding="utf-8")
    rects = list(RECT.finditer(svg))
    if len(rects) != 2:
        raise SystemExit(f"expected the plot frame and one legend frame, found {len(rects)} unfilled rectangles")
    plot, legend = sorted(rects, key=lambda m: float(m.group("x")))
    Path(dst).write_text(svg[:legend.start()] + svg[legend.end():], encoding="utf-8")
    print(f"removed the legend frame at x = {legend.group('x')} (plot frame at x = {plot.group('x')})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
