#!/usr/bin/env python3
"""python3 docs/img/make_charts.py : draws the pictures of README.md from the figures in docs/results/. No figure is typed in here."""
from __future__ import annotations

import json
import math
import statistics
from html import escape
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
BASE = "1CatRT v2.1.0"


class Theme(NamedTuple):
    paper: str
    ink: str
    muted: str
    grid: str
    ours: str
    base: str


# PLI Labs' maize and blue, the same on a light and on a dark page
MAIZE_AND_BLUE = Theme("#00274c", "#ffffff", "#b9cbe0", "#1f4b7a", "#ffcb05", "#6e93ba")
THEMES = {"light": MAIZE_AND_BLUE, "dark": MAIZE_AND_BLUE}
KINDS = ("prose", "law", "code", "reasoning")


class Figures:
    """One engine's runs, as tools/bench.py wrote them. A figure is the mean of its passes."""

    def __init__(self, name: str) -> None:
        self.rows = json.loads((RESULTS / f"{name}.json").read_text())["figures"]

    def mean(self, name: str, value: str) -> float:
        got = [r["values"][value] for r in self.rows if r["name"] == name]
        if not got:
            raise KeyError(f"{name} was not measured")
        return statistics.mean(got)

    def sizes(self, word: str) -> list[int]:
        """The sizes asked for in `read N`, `together N` and so on, smallest first."""
        return sorted({int(r["name"].split()[1]) for r in self.rows if r["name"].startswith(word + " ")})

    def contexts(self) -> list[int]:
        return sorted({int(r["name"].split()[2]) for r in self.rows if r["name"].startswith("write ")})


def short(tokens: float) -> str:
    return f"{tokens / 1000:.0f}K" if tokens >= 900 else f"{tokens:.0f}"


class Chart:
    def __init__(self, theme: Theme, width: int, height: int, title: str, about: str) -> None:
        self.c, self.w, self.h = theme, width, height
        self.out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="t d">',
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(about)}</desc>',
            f'<rect width="100%" height="100%" fill="{theme.paper}"/>',
            '<g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
        ]
        self.text(24, 34, title, 19, bold=True)

    def text(self, x: float, y: float, words: str, size: int = 14, *, bold: bool = False, muted: bool = False, anchor: str = "start", color: str = "") -> None:
        fill = color or (self.c.muted if muted else self.c.ink)
        self.out.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" font-weight="{600 if bold else 400}" fill="{fill}">{escape(words)}</text>')

    def bar(self, x: float, y: float, length: float, height: float, color: str) -> None:
        self.out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{length:.1f}" height="{height:.1f}" rx="2" fill="{color}"/>')

    def line(self, x: float, y: float, x2: float, y2: float, color: str = "", width: float = 1) -> None:
        self.out.append(f'<path d="M{x:.1f} {y:.1f} L{x2:.1f} {y2:.1f}" stroke="{color or self.c.grid}" stroke-width="{width}" fill="none"/>')

    def mark(self, x: float, y: float, y2: float) -> None:
        """A light line with a dark edge: seen on a bar and beside it."""
        self.line(x, y, x, y2, self.c.paper, 6)
        self.line(x, y, x, y2, self.c.ink, 2)

    def key(self, x: float, y: float, ours: str = "This build") -> None:
        self.bar(x, y - 10, 14, 10, self.c.ours)
        self.text(x + 21, y, ours, bold=True)
        self.bar(x + 116, y - 10, 14, 10, self.c.base)
        self.text(x + 137, y, BASE, muted=True)

    def save(self, name: str) -> None:
        (HERE / f"{name}.svg").write_text("\n".join([*self.out, "</g>", "</svg>", ""]))


def reading(theme: Theme, width: int, ours: Figures, base: Figures) -> Chart:
    sizes = ours.sizes("read")
    c = Chart(theme, width, 96 + 48 * len(sizes), "Reading a new prompt, tokens a second", "Tokens a second for each length of the prompt, this build and 1CatRT v2.1.0 on the same four cards.")
    c.key(24, 62)
    left, room = 132, width - 132 - 78
    top = max(f.mean(f"read {n}", "read_per_s") for n in sizes for f in (ours, base))
    for i, n in enumerate(sizes):
        y = 88 + 48 * i
        c.text(left - 14, y + 19, f"{short(ours.mean(f'read {n}', 'tokens'))} tokens", 14, anchor="end")
        for figures, color, dy, strong in ((ours, theme.ours, 0, True), (base, theme.base, 17, False)):
            speed = figures.mean(f"read {n}", "read_per_s")
            c.bar(left, y + dy, room * speed / top, 14, color)
            c.text(left + room * speed / top + 8, y + dy + 12, f"{speed:,.0f}", 14, bold=strong, muted=not strong)
    return c


def writing(theme: Theme, width: int, ours: Figures, base: Figures) -> Chart:
    contexts, wide = ours.contexts(), width > 600
    row, gap = 19, 16
    block = len(contexts) * row + gap
    panel = 40 + len(KINDS) * block
    c = Chart(theme, width, 78 + panel * (1 if wide else 2), "Writing in one chat, tokens a second", "Tokens a second by kind of text, length of the chat and temperature. A mark on each bar is 1CatRT v2.1.0 on the same four cards.")
    c.bar(24, 52, 14, 10, theme.ours)
    c.text(45, 62, "This build", bold=True)
    c.mark(152, 48, 66)
    c.text(162, 62, BASE, muted=True)
    top = max(f.mean(f"write {k} {n} {t}", "write_per_s") for k in KINDS for n in contexts for t in (0, 1) for f in (ours, base))
    span = (width - 48 - 28) / 2 if wide else width - 48
    for p, (t, name) in enumerate(((0, "Temperature 0"), (1, "Temperature 1"))):
        x, y0 = (24 + p * (span + 28), 88) if wide else (24, 88 + p * panel)
        c.text(x, y0 + 12, name, 15, bold=True)
        left, room = x + 124, span - 124 - 42
        for i, kind in enumerate(KINDS):
            y = y0 + 28 + i * block
            c.text(x, y + 12, kind.capitalize(), 14)
            for j, n in enumerate(contexts):
                speed, before = (f.mean(f"write {kind} {n} {t}", "write_per_s") for f in (ours, base))
                yy = y + j * row
                c.text(left - 8, yy + 12, short(ours.mean(f"write {kind} {n} {t}", "prompt_tokens")), 12, muted=True, anchor="end")
                c.bar(left, yy, room * speed / top, 15, theme.ours)
                c.mark(left + room * before / top, yy - 1, yy + 16)
                c.text(left + room * max(speed, before) / top + 7, yy + 12, f"{speed:.0f}", 13, bold=True)
    return c


def chats(theme: Theme, width: int, ours: Figures, base: Figures) -> Chart:
    sizes = ours.sizes("together")
    c = Chart(theme, width, 400, "Several chats writing at once, tokens a second together", "Sum of the writing speeds of 1 to 24 chats, this build and 1CatRT v2.1.0 on the same four cards.")
    if width < 600:
        c.out[-1] = c.out[-1].replace('font-size="19"', 'font-size="16"')
    c.key(24, 62)
    x0, x1, y0, y1 = 66, width - 74, 340, 96
    top = 500 * math.ceil(max(f.mean(f"together {n}", "write_per_s") for n in sizes for f in (ours, base)) / 500)
    at = lambda n, speed: (x0 + (x1 - x0) * n / sizes[-1], y0 - (y0 - y1) * speed / top)
    for v in range(0, top + 1, 500):
        c.line(x0, at(0, v)[1], x1, at(0, v)[1])
        c.text(x0 - 10, at(0, v)[1] + 5, f"{v:,}", 13, muted=True, anchor="end")
    for n in sizes:
        if n != 2:   # its label would touch those of 1 and 4
            c.text(at(n, 0)[0], y0 + 22, str(n), 13, muted=True, anchor="middle")
    c.text((x0 + x1) / 2, y0 + 45, "Chats at once", 13, muted=True, anchor="middle")
    for figures, color, up in ((base, theme.base, 22), (ours, theme.ours, -12)):
        points = [(n, figures.mean(f"together {n}", "write_per_s")) for n in sizes]
        places = [at(*p) for p in points]
        c.out.append(f'<path d="M{" L".join(f"{x:.1f} {y:.1f}" for x, y in places)}" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" fill="none"/>')
        for (n, speed), (x, y) in zip(points, places):
            c.out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="{theme.paper}" stroke-width="2"/>')
            if n >= 8:
                last = n == sizes[-1]
                c.text(x + 10 if last else x, y + 5 if last else y + up, f"{speed:,.0f}", 14, bold=figures is ours, muted=figures is not ours, anchor="start" if last else "middle")
    return c


def main() -> None:
    ours, base = Figures("this-build"), Figures("1catrt-2.1.0")
    for name, theme in THEMES.items():
        for draw in (reading, writing, chats):
            draw(theme, 880, ours, base).save(f"{draw.__name__}-{name}")
            draw(theme, 420, ours, base).save(f"{draw.__name__}-narrow-{name}")


if __name__ == "__main__":
    main()
