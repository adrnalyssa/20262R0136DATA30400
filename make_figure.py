import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

# Drawn close to the printed width (about 5.3 in) so the text stays readable after scaling.
plt.rcParams["font.family"] = "DejaVu Sans"
W, H = 7.6, 4.75
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

C = dict(grey="#f2f2f2", sp="#fbe3c8", spd="#c96f14", de="#d6e6f7", ded="#2f6eb5",
         fu="#d9f0d9", fud="#2e8b57", tr="#fff4c2", trd="#9a7400", edge="#3a3a3a")
T, B = 10.5, 9.2   # title / body font sizes


def panel(x, y, w, h, fc, ec, lw=1.3, ls="-", r=0.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.01,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, linestyle=ls))


def text(x, y, s, size=B, bold=False, color="#222222", ha="center", va="center", italic=False):
    ax.text(x, y, s, fontsize=size, fontweight="bold" if bold else "normal", color=color,
            ha=ha, va=va, style="italic" if italic else "normal", linespacing=1.25)


def arrow(p, q, color=None, lw=1.3, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=lw,
                                 color=color or C["edge"], linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def step(x, y, w, h, title, body, ec):
    panel(x, y, w, h, "white", ec, lw=1.0, r=0.06)
    text(x + w / 2, y + h - 0.2, title, size=B, bold=True)
    text(x + w / 2, y + (h - 0.3) / 2, body, size=B - 0.6)


# stage labels
text(0.08, 4.6, "Inputs", size=T, bold=True, ha="left", color="#555555")
text(1.72, 4.6, "Stage 1: retrieval", size=T, bold=True, ha="left", color="#555555")
text(5.22, 4.6, "Stage 2: fusion", size=T, bold=True, ha="left", color="#555555")

# inputs
panel(0.08, 2.4, 1.4, 1.95, C["grey"], C["edge"])
text(0.78, 4.12, "Test instance", size=T - 0.5, bold=True)
for k in range(5):
    yy = 3.78 - k * 0.24
    ax.add_patch(FancyBboxPatch((0.22, yy - 0.09), 1.12, 0.18, boxstyle="round,pad=0.005,rounding_size=0.03",
                                fc="white", ec="#999999", lw=0.7))
    text(0.32, yy, f"r{k + 1}", size=7, bold=True, color="#666666")
    ax.add_patch(Rectangle((0.45, yy - 0.025), 0.75 - 0.12 * (k % 3), 0.05, fc="#c8c8c8", ec="none"))
text(0.78, 2.58, "5 reviews", size=B - 0.6, italic=True)

panel(0.08, 0.12, 1.4, 2.0, C["grey"], C["edge"])
text(0.78, 1.85, "Catalog", size=T - 0.5, bold=True)
text(0.78, 1.05, "50,000\nproducts\n(metadata)", size=B - 0.4)

# sparse branch
panel(1.7, 2.62, 3.3, 1.73, C["sp"], C["spd"])
text(1.82, 4.17, "BM25 (sparse)", size=T - 0.5, bold=True, ha="left", color=C["spd"])
step(1.8, 2.72, 0.95, 1.2, "Query", "5 reviews\njoined", C["spd"])
step(2.88, 2.72, 1.0, 1.2, "Docs", "metadata\n+ training\nreviews", C["spd"])
step(4.0, 2.72, 0.9, 1.2, "Score", "BM25\ntop-100", C["spd"])
arrow((2.75, 3.3), (2.88, 3.3), C["spd"])
arrow((3.88, 3.3), (4.0, 3.3), C["spd"])

# dense branch
panel(1.7, 0.12, 3.3, 2.3, C["de"], C["ded"])
text(1.82, 2.24, "Dense (fine-tuned)", size=T - 0.5, bold=True, ha="left", color=C["ded"])
step(1.8, 0.82, 0.95, 1.22, "Encode", "each\nreview", C["ded"])
panel(2.88, 0.82, 1.0, 1.22, "white", C["ded"], lw=1.0, r=0.06)
text(3.38, 1.84, "Mean", size=B, bold=True)
for k in range(5):
    ax.add_patch(Rectangle((2.97 + k * 0.1, 1.0), 0.065, 0.55, fc=C["ded"], alpha=0.3 + 0.12 * k, ec="none"))
text(3.53, 1.27, "→", size=B + 1, bold=True)
ax.add_patch(Rectangle((3.63, 1.0), 0.1, 0.55, fc=C["ded"], ec="none"))
text(3.8, 1.27, "q", size=B + 1, bold=True, color=C["ded"])
step(4.0, 0.82, 0.9, 1.22, "Cosine", "q vs.\nproducts\ntop-100", C["ded"])
panel(1.8, 0.24, 3.1, 0.42, "white", C["ded"], lw=1.0, r=0.06)
text(3.35, 0.45, "product embeddings (metadata)", size=B - 0.6)
arrow((2.75, 1.43), (2.88, 1.43), C["ded"])
arrow((3.88, 1.43), (4.0, 1.43), C["ded"])
arrow((4.45, 0.66), (4.45, 0.82), C["ded"])

# inputs -> branches
arrow((1.48, 3.3), (1.8, 3.3))
arrow((1.48, 2.5), (1.8, 1.5))
arrow((1.48, 0.45), (1.8, 0.45))

# fusion and output
panel(5.22, 2.05, 1.25, 2.3, C["fu"], C["fud"])
text(5.845, 4.1, "Weighted", size=T - 0.5, bold=True, color=C["fud"])
text(5.845, 3.86, "RRF", size=T - 0.5, bold=True, color=C["fud"])
text(5.845, 3.2, r"$\frac{\alpha}{r_{\mathrm{BM25}}}+\frac{1-\alpha}{r_{\mathrm{dense}}}$", size=B + 0.6)
text(5.845, 2.5, r"$\alpha = 0.3$", size=B)
arrow((5.0, 3.3), (5.22, 3.3), C["spd"])
arrow((4.9, 1.6), (5.22, 2.3), C["ded"])

panel(6.62, 2.05, 0.9, 2.3, "white", C["fud"])
text(7.07, 4.1, "Top-10", size=T - 0.5, bold=True, color=C["fud"])
for k in range(10):
    yy = 3.8 - k * 0.165
    text(6.76, yy, f"{k + 1}", size=6.3, color="#555555")
    ax.add_patch(Rectangle((6.88, yy - 0.045), 0.55 - 0.035 * k, 0.09, fc=C["fud"], alpha=0.9 - 0.06 * k, ec="none"))
arrow((6.47, 3.2), (6.62, 3.2), C["fud"])

# offline training
panel(5.22, 0.12, 2.3, 1.45, C["tr"], C["trd"], ls="--")
text(6.37, 1.33, "Offline training", size=T - 0.5, bold=True, color=C["trd"])
text(6.37, 0.72, "20k labelled review groups\nlist-wise contrastive loss\n(in-batch negatives)", size=B - 0.8)
arrow((5.22, 1.1), (5.0, 1.1), C["trd"], ls="--")
text(6.37, 1.8, "training reviews → BM25 docs", size=B - 1.4, italic=True, color=C["trd"])
arrow((5.5, 1.57), (3.4, 2.72), C["trd"], ls="--", rad=0.18)

fig.savefig("framework.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig("framework.png", dpi=220, bbox_inches="tight", pad_inches=0.03)
