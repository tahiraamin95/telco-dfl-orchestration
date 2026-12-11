"""Fig. 1: framework overview (v2 paper).

Drawn in millimetres at final size: 177.5 mm (IEEE Access text width) x 77 mm.
Writes figures/fig_framework.{pdf,svg,png} in figures/.
Run: CUDA_VISIBLE_DEVICES="".venv/Scripts/python.exe scripts/v2/s7_framework_figure.py
At the end every registered label is checked to lie inside its box.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

W, H = 177.5, 77.0
NAVY, AMBER, GREY, TEAL = "#0B3C5D", "#E8A317", "#7A8691", "#0E8C7A"
INK, SUB = "#1E2329", "#4A5560"
PANEL_FILL, PANEL_EDGE = "#F3F5F7", "#D5DAE0"
GREY_TINT = "#D3D8DD"                    # light tint of GREY for the grid chip (dark text stays readable in print)
FS, FS_S, FS_H = 6.2, 5.6, 6.8          # body, small, panel header (pt)

plt.rcParams.update({
    "font.family": "Arial", "svg.fonttype": "none",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

CHECK = []   # (text artist, (x0, y0, x1, y1) box it must stay inside)


# ------------------------------------------------------------------ helpers
def rbox(x0, y0, x1, y1, fc="white", ec=GREY, lw=0.6, r=1.4, z=2, ls="-"):
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls)
    ax.add_patch(p)
    return (x0, y0, x1, y1)


def txt(x, y, s, box=None, size=FS, color=INK, weight="normal", style="normal",
        ha="center", va="center", z=6):
    t = ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, fontstyle=style,
                ha=ha, va=va, zorder=z)
    if box is not None:
        CHECK.append((t, box))
    return t


def arrow(p0, p1, color=INK, lw=0.8, rad=0.0, ls="-", z=4, ms=6):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                        connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=z,
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def step(x, y, n, r=1.55):
    ax.add_patch(Circle((x, y), r, fc=NAVY, ec="none", zorder=7))
    ax.text(x, y - 0.05, str(n), fontsize=FS_S, color="white", fontweight="bold",
            ha="center", va="center", zorder=8)


# ------------------------------------------------------------------ icons (flat, same line weight)
def icon_chart(x, y, s=4.4, c=NAVY):
    ax.add_patch(Rectangle((x - s / 2, y - s / 2), s, s, fc="none", ec=c, lw=0.6, zorder=6))
    xs = x - s / 2 + np.array([0.15, 0.38, 0.6, 0.85]) * s
    ys = y - s / 2 + np.array([0.25, 0.5, 0.38, 0.78]) * s
    ax.plot(xs, ys, color=c, lw=0.8, zorder=7, solid_capstyle="round")


def icon_sun(x, y, r=1.0, c=AMBER, z=6):
    ax.add_patch(Circle((x, y), r, fc=c, ec="none", zorder=z))
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        ax.plot([x + 1.45 * r * np.cos(a), x + 1.95 * r * np.cos(a)],
                [y + 1.45 * r * np.sin(a), y + 1.95 * r * np.sin(a)],
                color=c, lw=0.6, zorder=z, solid_capstyle="round")


def icon_suncloud(x, y):
    icon_sun(x + 0.8, y + 0.7, r=0.9, z=6)
    for cx, cy, r in [(x - 0.9, y - 0.6, 0.9), (x + 0.15, y - 0.15, 1.2), (x + 1.2, y - 0.7, 0.8)]:
        ax.add_patch(Circle((cx, cy), r, fc=GREY, ec="none", zorder=7))
    ax.add_patch(Rectangle((x - 0.9, y - 1.5), 2.1, 0.9, fc=GREY, ec="none", zorder=7))


def icon_panel(x, y, w=5.0, h=2.4, c=AMBER, z=6):
    """Solar panel: slanted parallelogram with white cell lines."""
    sk = 0.45 * h
    pts = [(x - w / 2 - sk / 2, y - h / 2), (x + w / 2 - sk / 2, y - h / 2),
           (x + w / 2 + sk / 2, y + h / 2), (x - w / 2 + sk / 2, y + h / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=c, ec=c, lw=0.4, zorder=z))
    for f in (1 / 3, 2 / 3):
        xa = x - w / 2 - sk / 2 + f * w
        ax.plot([xa, xa + sk], [y - h / 2, y + h / 2], color="white", lw=0.45, zorder=z + 1)
    ax.plot([x - w / 2, x + w / 2], [y, y], color="white", lw=0.45, zorder=z + 1)


def icon_rack(x, y, w=5.2, h=4.6, c=NAVY, z=6):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.5",
                                fc=c, ec="none", zorder=z))
    for i in range(3):
        yy = y - h / 2 + (i + 0.5) * h / 3
        ax.plot([x - w / 2 + 0.7, x + w / 2 - 1.6], [yy, yy], color="white", lw=0.5, zorder=z + 1)
        ax.add_patch(Circle((x + w / 2 - 0.9, yy), 0.28, fc=AMBER, ec="none", zorder=z + 1))
    for i in (1, 2):
        yy = y - h / 2 + i * h / 3
        ax.plot([x - w / 2 + 0.3, x + w / 2 - 0.3], [yy, yy], color="white", lw=0.25, alpha=0.5, zorder=z + 1)


def icon_clock(x, y, r=1.7, c=NAVY):
    ax.add_patch(Circle((x, y), r, fc="white", ec=c, lw=0.7, zorder=7))
    ax.plot([x, x], [y, y + 0.65 * r], color=c, lw=0.7, zorder=8, solid_capstyle="round")
    ax.plot([x, x + 0.5 * r], [y, y - 0.25 * r], color=c, lw=0.7, zorder=8, solid_capstyle="round")


def icon_bolt(x, y, s=1.0, c="white", z=8):
    pts = np.array([(0.15, 1.0), (-0.45, -0.05), (-0.02, -0.05), (-0.2, -1.0),
                    (0.45, 0.15), (0.02, 0.15), (0.3, 1.0)]) * s
    ax.add_patch(Polygon(pts + [x, y], closed=True, fc=c, ec="none", zorder=z))


def icon_tower(x, y0, h=8.0, c=GREY):
    """Transmission tower standing on (x, y0)."""
    top = y0 + h
    leg = 2.0
    kw = dict(color=c, lw=0.6, zorder=6, solid_capstyle="round", solid_joinstyle="round")
    ax.plot([x - leg, x, x + leg], [y0, top, y0], **kw)
    for f, half in [(0.72, 2.4), (0.5, 1.8)]:
        yy = y0 + f * h
        ax.plot([x - half, x + half], [yy, yy], **kw)
    for f0, f1 in [(0.0, 0.25), (0.25, 0.5)]:
        ya, yb = y0 + f0 * h, y0 + f1 * h
        wa, wb = leg * (1 - f0), leg * (1 - f1)
        ax.plot([x - wa, x + wb], [ya, yb], color=c, lw=0.4, zorder=6)
        ax.plot([x + wa, x - wb], [ya, yb], color=c, lw=0.4, zorder=6)
    for side in (-1, 1):
        ax.plot([x + side * 2.4, x + side * 2.4], [y0 + 0.72 * h, y0 + 0.72 * h - 0.8], **kw)


def pill(x0, x1, y, fc, label_bold, label, icon, tc=INK, ic=NAVY, ec="none"):
    h = 4.4
    b = rbox(x0, y - h / 2, x1, y + h / 2, fc=fc, ec=ec, lw=0.6, r=h / 2, z=5)
    ix = x0 + 2.6
    if icon == "sun":
        icon_sun(ix, y, r=0.7, c=ic, z=7)
    else:
        icon_bolt(ix, y, s=1.35, c=ic)
    t1 = txt(ix + 2.1, y - 0.05, label_bold, box=b, size=FS_S, color=tc, weight="bold", ha="left")
    fig.canvas.draw()
    bb = t1.get_window_extent().transformed(ax.transData.inverted())
    txt(bb.x1 + 0.8, y - 0.05, label, box=b, size=FS_S, color=tc, ha="left")
    return b


# ------------------------------------------------------------------ panels
PY0, PY1 = 16.5, 76.0
P1 = (1.0, 63.0); P2 = (65.0, 114.0); P3 = (116.0, 176.5)
for (x0, x1), title in [(P1, "DATA AND FORECASTING"), (P2, "EVERY 15 MINUTES"),
                        (P3, "SOLAR-POWERED EDGE SITES")]:
    b = rbox(x0, PY0, x1, PY1, fc=PANEL_FILL, ec=PANEL_EDGE, lw=0.6, r=2.2, z=1)
    txt(x0 + 2.2, PY1 - 3.0, title, box=b, size=FS_H, color=NAVY, weight="bold", ha="left")
P3BOX = (P3[0], PY0, P3[1], PY1)

# ------------------------------------------------------------------ panel 1: inputs
CX0, CX1 = 3.0, 27.5
KY0_, KY1_ = 19.0, 70.0                  # Chronos-2 box bottom and top (also used below)
CH = 14.0
_gap = (KY1_ - KY0_ - 3 * CH) / 2
_yc = [KY1_ - CH / 2 - i * (CH + _gap) for i in range(3)]
cards = [
    (_yc[0], "Azure traces", ["LLM requests", "and tokens"], "chart"),
    (_yc[1], "Open-Meteo", ["archived weather", "forecasts (for PV)"], "cloud"),
    (_yc[2], "PVGIS", ["solar output", "per site"], "panel"),
]
for yc, title, sub, ic in cards:
    b = rbox(CX0, yc - CH / 2, CX1, yc + CH / 2, fc="white", ec=PANEL_EDGE, lw=0.6)
    ix, iy = CX0 + 3.4, yc + 3.1
    if ic == "chart":
        icon_chart(ix, iy, s=3.6)
    elif ic == "cloud":
        icon_suncloud(ix, iy - 0.1)
    else:
        icon_panel(ix, iy, w=3.6, h=2.2)
    txt(CX0 + 6.6, iy - 0.05, title, box=b, size=FS, weight="bold", ha="left")
    txt(CX0 + 1.8, yc - 1.0, sub[0], box=b, size=FS_S, color=SUB, ha="left")
    txt(CX0 + 1.8, yc - 3.5, sub[1], box=b, size=FS_S, color=SUB, ha="left")

# Chronos-2 box
KX0, KX1, KY0, KY1 = 30.5, 62.0, KY0_, KY1_
kb = rbox(KX0, KY0, KX1, KY1, fc="white", ec=NAVY, lw=0.8)
step(KX0 + 3.0, KY1 - 3.2, 1)
_kt = txt(KX0 + 5.3, KY1 - 3.2, "Chronos-2", box=kb, size=FS, weight="bold", ha="left")
fig.canvas.draw()
_kb = _kt.get_window_extent().transformed(ax.transData.inverted())
txt(_kb.x1 + 0.8, KY1 - 3.2, "(fine-tuned)", box=kb, size=FS_S, color=SUB, ha="left")
for yc, _, _, _ in cards:
    arrow((CX1, yc), (KX0, yc), color=NAVY, lw=0.8)

# mini forecast: history, "now", dashed median and shaded band; demand (navy) and PV (amber)
fx0, fx1, fy0 = KX0 + 3.0, KX1 - 3.0, 53.0
fw = fx1 - fx0
now = fx0 + 0.42 * fw
ax.plot([fx0, fx1], [fy0, fy0], color=PANEL_EDGE, lw=0.5, zorder=3)
xh = np.linspace(fx0, now, 30)
dem_h = fy0 + 5.2 + 1.2 * np.sin((xh - fx0) / fw * 7) + 0.6 * np.sin((xh - fx0) / fw * 19)
xf = np.linspace(now, fx1, 30)
u = (xf - now) / (fx1 - now)
dem_m = dem_h[-1] + 1.4 * np.sin(u * 2.6)
spread = 0.3 + 1.9 * u
ax.fill_between(xf, dem_m - spread, dem_m + spread, color=NAVY, alpha=0.15, lw=0, zorder=3)
ax.plot(xh, dem_h, color=NAVY, lw=0.8, zorder=4)
ax.plot(xf, dem_m, color=NAVY, lw=0.8, ls=(0, (2, 1)), zorder=4)
pv_x = np.linspace(fx0, fx1, 60)
pv = fy0 + 4.0 * np.clip(np.sin((pv_x - fx0) / fw * np.pi), 0, None) ** 1.5
pvf = pv_x >= now
sp = 0.2 + 1.3 * (pv_x - now) / (fx1 - now)
ax.fill_between(pv_x[pvf], np.maximum(fy0, pv[pvf] - sp[pvf]), pv[pvf] + sp[pvf],
                color=AMBER, alpha=0.28, lw=0, zorder=3)
ax.plot(pv_x[~pvf], pv[~pvf], color=AMBER, lw=0.8, zorder=4)
ax.plot(pv_x[pvf], pv[pvf], color=AMBER, lw=0.8, ls=(0, (2, 1)), zorder=4)
ax.plot([now, now], [fy0, fy0 + 9.0], color=SUB, lw=0.4, ls=(0, (1, 1)), zorder=4)
txt(now, fy0 + 9.9, "now", box=kb, size=FS_S - 0.6, color=SUB)
txt((KX0 + KX1) / 2, fy0 - 2.3, "2-h demand + PV forecast", box=kb, size=FS_S, color=SUB)

# heads
HX0, HX1 = KX0 + 1.6, KX1 - 1.6
ab = rbox(HX0, 37.0, HX1, 46.0, fc="#ECEFF2", ec=GREY, lw=0.6)
txt((HX0 + HX1) / 2, 43.4, "Accuracy head", box=ab, size=FS, weight="bold")
txt((HX0 + HX1) / 2, 39.6, "trained on forecast loss", box=ab, size=FS_S, color=SUB)
db = rbox(HX0, 21.5, HX1, 34.0, fc="#E3F3F0", ec=TEAL, lw=1.0)
txt((HX0 + HX1) / 2, 30.6, "Decision-focused head", box=db, size=FS, weight="bold", color=TEAL)
txt((HX0 + HX1) / 2, 27.2, "trained on decision cost", box=db, size=FS_S, color=SUB)
txt((HX0 + HX1) / 2 + 3.6, 24.0, "+ forecast loss", box=db, size=FS_S, color=SUB, ha="right")
txt((HX0 + HX1) / 2 + 4.6, 24.0, "(ours)", box=db, size=FS_S, color=TEAL, weight="bold", ha="left")

# ------------------------------------------------------------------ panel 2: planner
QX0, QX1 = 67.0, 112.0
pb = rbox(QX0, 44.0, QX1, 70.0, fc="white", ec=NAVY, lw=0.8)
step(QX0 + 3.0, 66.8, 2)
txt(QX0 + 5.3, 66.8, "Start-up-aware planner", box=pb, size=FS, weight="bold", ha="left")
icon_clock(QX1 - 3.4, 66.8, r=1.6)
txt(QX0 + 2.0, 62.6, "GPU replicas per site, decided ahead", box=pb, size=FS_S, color=SUB, ha="left")
T0, T1, T2 = QX0 + 5.0, QX0 + 26.0, QX1 - 5.5
ty = 52.5
TW = T0 + (T1 - T0) / 3.0                     # warm-up = last 10 of the 15 minutes (omega = 2/3)
ax.plot([T0, TW], [ty, ty], color=NAVY, lw=0.8, zorder=4)
ax.add_patch(Rectangle((TW, ty - 1.5), T1 - TW, 3.0, fc=AMBER, ec="none", zorder=4))
txt((TW + T1) / 2, ty - 0.05, "10-min warm-up", box=(TW, ty - 1.6, T1, ty + 1.6), size=FS_S - 1.2, color=INK, weight="bold")
arrow((T1, ty), (QX1 - 2.5, ty), color=NAVY, lw=0.8)
for xx in (T0, T1, T2):
    ax.plot([xx, xx], [ty - 2.0, ty + 2.0], color=NAVY, lw=0.8, zorder=5)
for xx, top, bot in [(T0, "now", "(plan)"), (T1, "+15 min", "(GPUs ready)"), (T2, "+2 h", "(horizon)")]:
    txt(xx, ty + 3.6, top, box=pb, size=FS_S, weight="bold", color=NAVY)
    txt(xx, ty - 3.6, bot, box=pb, size=FS_S, color=SUB)

arrow(((QX0 + QX1) / 2, 44.0), ((QX0 + QX1) / 2, 40.0), color=NAVY, lw=0.8)
txt((QX0 + QX1) / 2 + 1.0, 42.0, "ready replicas", box=(QX0, 40.0, QX1, 44.0), size=FS_S - 0.6, color=SUB, ha="left")

rb = rbox(QX0, 19.0, QX1, 40.0, fc="white", ec=NAVY, lw=0.8)
step(QX0 + 3.0, 36.8, 3)
txt(QX0 + 5.3, 36.8, "Solar-first routing (LP)", box=rb, size=FS, weight="bold", ha="left")
txt(QX0 + 2.0, 32.6, "split the load where it costs least", box=rb, size=FS_S, color=SUB, ha="left")
pill(QX0 + 1.6, QX0 + 20.6, 27.4, AMBER, "1st", "spare solar", "sun", tc=NAVY, ic=NAVY)
pill(QX0 + 22.4, QX1 - 1.6, 27.4, GREY_TINT, "then", "grid power", "bolt", tc=INK, ic="#4F5A65", ec=GREY)
arrow((QX0 + 21.6, 27.4), (QX0 + 24.2, 27.4), color=NAVY, lw=0.6, ms=4.5)
txt(QX0 + 2.0, 22.0, "penalty if p99 time-to-first-token > 1.5 s", box=rb, size=FS_S,
    color=SUB, style="italic", ha="left")

arrow((KX1, 57.0), (QX0, 57.0), color=NAVY, lw=0.8)

# ------------------------------------------------------------------ panel 3: sites
step(P3[0] + 3.4, 69.0, 4)
txt(P3[0] + 5.7, 69.0, "Serve", box=P3BOX, size=FS, weight="bold", ha="left")
sites = [("Madrid", "4×H100"), ("Barcelona", "4×H100"), ("Valencia", "4×A100"),
         ("Seville", "4×A100"), ("Bilbao", "4×A100")]
SX = 136.0
LX = SX + 5.2
BUSX = 164.0
ys = [61.5, 52.8, 44.1, 35.4, 26.7]
src_y = [36.5, 33.0, 29.5, 26.0, 22.5]
site_labels = []
for k, ((name, gpu), y) in enumerate(zip(sites, ys)):
    icon_panel(SX, y + 2.9, w=4.6, h=1.9)
    icon_rack(SX, y - 0.9, w=5.0, h=4.4)
    t_n = txt(LX, y + 1.1, name, box=P3BOX, size=FS, weight="bold", ha="left")
    t_g = txt(LX, y - 1.8, gpu, box=P3BOX, size=FS_S, color=SUB, ha="left")
    site_labels.extend([t_n, t_g])
    col = AMBER if k < 4 else GREY
    rad = -0.18 if y > src_y[k] else 0.18
    arrow((QX1, src_y[k]), (SX - 3.0, y - 0.9), color=col, lw=1.0, rad=rad, ms=5.5)

# dashed grid links: all start at one x, just after the longest site label
fig.canvas.draw()
lab_end = max(t.get_window_extent().transformed(ax.transData.inverted()).x1 for t in site_labels)
for y in ys:
    ax.plot([lab_end + 1.5, BUSX], [y - 0.9, y - 0.9], color=GREY, lw=0.6, ls=(0, (2.2, 1.4)), zorder=3)
    ax.add_patch(Circle((BUSX, y - 0.9), 0.45, fc=GREY, ec="none", zorder=4))

ax.plot([BUSX, BUSX], [ys[-1] - 0.9, 63.0], color=GREY, lw=0.9, zorder=3)
icon_tower(BUSX, 63.0, h=8.0)

LG_Y = 19.6
lx = 147.0
ax.plot([lx, lx + 4.0], [LG_Y, LG_Y], color=AMBER, lw=1.2, zorder=5)
txt(lx + 5.0, LG_Y, "solar-powered", box=P3BOX, size=FS_S, color=SUB, ha="left")
fig.canvas.draw()
lg_end = CHECK[-1][0].get_window_extent().transformed(ax.transData.inverted()).x1
gx = lg_end + 2.5
ax.plot([gx, gx + 4.0], [LG_Y, LG_Y], color=GREY, lw=1.2, zorder=5)
txt(gx + 5.0, LG_Y, "grid", box=P3BOX, size=FS_S, color=SUB, ha="left")

# ------------------------------------------------------------------ cost box and offline loop
PCX = (P3[0] + P3[1]) / 2
cb = rbox(PCX - 28.0, 2.2, PCX + 28.0, 12.2, fc="white", ec=TEAL, lw=1.0)
txt(PCX, 9.2, "Cost per step", box=cb, size=FS, weight="bold", color=INK)
txt(PCX, 5.2, "grid energy + facility energy + SLO violations + GPU start-ups", box=cb, size=FS_S, color=SUB)
arrow((PCX, PY0), (PCX, 12.2), color=TEAL, lw=1.0)
LOOP_Y = 7.2
DX = (HX0 + HX1) / 2
ax.plot([PCX - 28.0, DX], [LOOP_Y, LOOP_Y], color=TEAL, lw=0.9, ls=(0, (3, 2)), zorder=4)
arrow((DX, LOOP_Y), (DX, 21.5), color=TEAL, lw=0.9, ls=(0, (3, 2)))
txt((DX + PCX - 28.0) / 2, LOOP_Y + 2.2,
    "offline training: LP-relaxed regret vs. a perfect-information plan",
    box=(DX, 0, PCX - 28.0, PY0), size=FS_S, color=TEAL, style="italic")

# ------------------------------------------------------------------ check labels stay inside their boxes
fig.canvas.draw()
inv = ax.transData.inverted()
bad = []
for t, (x0, y0, x1, y1) in CHECK:
    bb = t.get_window_extent().transformed(inv)
    m = 0.3
    if bb.x0 < x0 + m or bb.x1 > x1 - m or bb.y0 < y0 + m or bb.y1 > y1 - m:
        bad.append((t.get_text(), round(bb.x0, 1), round(bb.x1, 1), round(bb.y0, 1), round(bb.y1, 1),
                    (x0, y0, x1, y1)))
print("labels checked:", len(CHECK), "outside:", len(bad))
for b in bad:
    print("  OUTSIDE", b)

OUT.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "svg"):
    fig.savefig(OUT / f"fig_framework.{ext}", facecolor="white")
fig.savefig(OUT / "fig_framework.png", dpi=600, facecolor="white")
print("wrote", OUT / "fig_framework.{pdf,svg,png}")
