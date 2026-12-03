"""Render README charts as static SVGs into results/charts/."""

from pathlib import Path

import pandas as pd

ORDER = ["fp16", "int8", "int4"]
OUT = Path("results/charts")

# Measured separately: `du -sh models/*` and output tokens / latency (see README).
SIZE_GB = {"fp16": 2.9, "int8": 1.5, "int4": 0.84}
TOKENS_PER_S = {"fp16": 47.3, "int8": 78.1, "int4": 100.2}

STYLE = """<style>
  svg { --surface:#ffffff; --text:#191919; --muted:#666666; --grid:#e0e0e0;
        --bar:#257de0; --pos:#257de0; --neg:#ec4647; }
  @media (prefers-color-scheme: dark) {
    svg { --surface:#191919; --text:#efefef; --muted:#9c9c9c; --grid:#383838;
          --bar:#338ced; --pos:#338ced; --neg:#eb6263; }
  }
  text { font-family: -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif; fill: var(--text); }
  .muted { fill: var(--muted); }
  .title { font-size: 14px; font-weight: 600; }
  .sub { font-size: 11px; }
  .label { font-size: 12px; }
  .value { font-size: 12px; font-variant-numeric: tabular-nums; }
</style>"""

R = 4  # rounded data-end radius
H = 20  # bar thickness


def bar(x0: float, y: float, w: float, color: str, right: bool = True) -> str:
    """Horizontal bar, square at the baseline x0, rounded at the data end."""
    if w < 0.5:
        return ""
    r = min(R, w)
    d = w - r
    s = 1 if right else -1
    sweep = 1 if right else 0
    return (
        f'<path fill="{color}" d="M{x0},{y} h{s * d} a{r},{r} 0 0 {sweep} {s * r},{r} '
        f'v{H - 2 * r} a{r},{r} 0 0 {sweep} {-s * r},{r} h{-s * d} z"/>'
    )


def svg(width: int, height: int, body: list[str], label: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{label}">\n{STYLE}\n'
        f'<rect width="100%" height="100%" fill="var(--surface)"/>\n'
        + "\n".join(b for b in body if b)
        + "\n</svg>\n"
    )


def overview(scores: dict) -> str:
    panels = [
        ("Mean quality score", "1-10, higher is better", scores, 10, "{:.2f}"),
        ("Generation speed", "median tokens/s, higher is better", TOKENS_PER_S, 120, "{:.0f}"),
        ("Size on disk", "GB, lower is better", SIZE_GB, 3, "{:.2f} GB"),
    ]
    pw, label_w, bar_w, top = 250, 44, 150, 64
    body = []
    for i, (title, sub, data, vmax, fmt) in enumerate(panels):
        px = 16 + i * pw
        body.append(f'<text class="title" x="{px}" y="24">{title}</text>')
        body.append(f'<text class="sub muted" x="{px}" y="42">{sub}</text>')
        x0 = px + label_w
        body.append(f'<line x1="{x0}" y1="{top - 6}" x2="{x0}" y2="{top + 3 * 32 - 6}" stroke="var(--grid)"/>')
        for j, p in enumerate(ORDER):
            y = top + j * 32
            w = data[p] / vmax * bar_w
            body.append(f'<text class="label muted" x="{px}" y="{y + 15}">{p}</text>')
            body.append(bar(x0, y, w, "var(--bar)"))
            body.append(f'<text class="value" x="{x0 + w + 6}" y="{y + 15}">{fmt.format(data[p])}</text>')
    return svg(16 + 3 * pw, top + 3 * 32 + 8, body, "Mean score, speed and size for fp16, int8 and int4")


def category_change(by_cat: pd.DataFrame) -> str:
    cats = list(by_cat.index)
    pw, label_w, half, top, row = 340, 130, 80, 68, 30
    body = []
    for i, p in enumerate(["int8", "int4"]):
        px = 16 + i * pw
        zero = px + label_w + half
        body.append(f'<text class="title" x="{px}" y="24">{p} vs fp16</text>')
        body.append(f'<text class="sub muted" x="{px}" y="42">score change by category; right of the line is better</text>')
        body.append(f'<line x1="{zero}" y1="{top - 8}" x2="{zero}" y2="{top + len(cats) * row - 6}" stroke="var(--muted)"/>')
        for j, c in enumerate(cats):
            y = top + j * row
            v = round(by_cat.loc[c, p] - by_cat.loc[c, "fp16"], 1)
            v = v or 0.0  # avoid "-0.0"
            w = abs(v) / 2 * half  # +/-2 points spans the half-width
            body.append(f'<text class="label muted" x="{px}" y="{y + 15}">{c.replace("_", " ")}</text>')
            if v >= 0:
                body.append(bar(zero, y, w, "var(--pos)"))
                body.append(f'<text class="value" x="{zero + w + 6}" y="{y + 15}">{f"{v:+.1f}" if v else "0.0"}</text>')
            else:
                body.append(bar(zero, y, w, "var(--neg)", right=False))
                body.append(f'<text class="value" text-anchor="end" x="{zero - w - 6}" y="{y + 15}">{v:+.1f}</text>')
    return svg(16 + 2 * pw, top + len(cats) * row + 6, body, "Score change versus fp16 by category for int8 and int4")


df = pd.read_csv("results/eval-result.csv")
scores = df.groupby("precision")["score"].mean().to_dict()
by_cat = df.pivot_table(index="category", columns="precision", values="score")
assert (by_cat[["int8", "int4"]].sub(by_cat["fp16"], axis=0).abs() <= 2).all().all(), "rescale: change exceeds +/-2"

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "overview.svg").write_text(overview(scores))
(OUT / "category-change.svg").write_text(category_change(by_cat))
print("wrote", *sorted(p.name for p in OUT.glob("*.svg")))
