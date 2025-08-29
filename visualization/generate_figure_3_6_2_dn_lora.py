import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, ArrowStyle
from matplotlib.patches import ConnectionPatch
import matplotlib as mpl

# Figure 3-6-2: DN-LoRA schematic
def draw_box(ax, xy, width, height, text, fc="#f5f5f5", ec="#333333", lw=1.2, r=0.06, fontsize=10):
	box = FancyBboxPatch((xy[0], xy[1]), width, height,
		boxstyle=mpl.patches.BoxStyle("Round", rounding_size=r*min(width, height)),
		facecolor=fc, edgecolor=ec, linewidth=lw)
	ax.add_patch(box)
	ax.text(xy[0] + width/2, xy[1] + height/2, text,
		ha="center", va="center", fontsize=fontsize)
	return box


def draw_arrow(ax, xy_from, xy_to, color="#333333", lw=1.2, style="-|>"):
	ax.annotate("", xy=xy_to, xytext=xy_from,
		arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=4, shrinkB=4))


def main(output_path="figure_3_6_2_dn_lora.png"):
	plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
	plt.rcParams["axes.unicode_minus"] = False

	fig, ax = plt.subplots(figsize=(12, 6))
	ax.axis("off")
	ax.set_xlim(0, 10)
	ax.set_ylim(0, 6)

	# Shared backbone block (center left)
	backbone = draw_box(ax, (1.0, 2.0), 2.2, 2.0,
		"Shared Backbone\nTransformer Encoder", fc="#e8f0fe")

	# Day LoRA branch (top-right)
	day_lora = draw_box(ax, (4.0, 3.3), 2.4, 1.6,
		"Day LoRA branch\n(low-rank adapters)", fc="#e6f4ea")

	# Night LoRA branch (bottom-right)
	night_lora = draw_box(ax, (4.0, 1.1), 2.4, 1.6,
		"Night LoRA branch\n(low-rank adapters)", fc="#fde7e9")

	# Head (final regression)
	head = draw_box(ax, (7.2, 2.2), 2.0, 1.6, "Regression Head\nŷ = a·y + b", fc="#fff3cd")

	# Connections from backbone to branches
	draw_arrow(ax, (3.2, 3.0), (4.0, 4.1))
	draw_arrow(ax, (3.2, 3.0), (4.0, 2.1))

	# Masking / gating box
	gate = draw_box(ax, (4.1, 0.2), 2.2, 0.7,
		"Night mask m_night = 1[h∈[0,6))\nDay weight = 1 - m_night",
		fc="#f1f3f4")

	# Merge arrows to head with weighted sum annotation
	draw_arrow(ax, (6.4, 4.1), (7.2, 3.4))
	draw_arrow(ax, (6.4, 2.1), (7.2, 2.6))
	ax.text(6.7, 3.6, "+ (1-m_night)·f_day(X)", fontsize=9, ha="left", va="bottom")
	ax.text(6.7, 2.0, "+ m_night·f_night(X)", fontsize=9, ha="left", va="bottom")

	# Input box
	inp = draw_box(ax, (0.2, 2.6), 0.6, 0.8, "Input\nX (2h×24ch)")
	draw_arrow(ax, (0.8, 3.0), (1.0, 3.0))

	# Legend-like notes (right bottom)
	ax.text(0.2, 0.2,
		"Figure 3-6-2. DN-LoRA schematic: a shared Transformer backbone feeds two\n"
		"LoRA branches (day/night). A binary mask m_night gates the outputs and\n"
		"forms a weighted sum to the regression head. Low-rank adapters modify only\n"
		"selected linear layers; the backbone weights remain frozen during personalization.",
		fontsize=9, ha="left", va="bottom")

	# Equations panel (top)
	ax.text(0.2, 5.7,
		"LoRA:  W' = W + (α/r)·B A   (ΔW = B A)\n"
		"DN gating:  ŷ = (1-m_night)·f_day(X) + m_night·f_night(X)",
		fontsize=10, ha="left", va="top")

	plt.tight_layout()
	plt.savefig(f"{output_path}", dpi=300, bbox_inches="tight")
	print(f"Saved {output_path}")


if __name__ == "__main__":
	main()
