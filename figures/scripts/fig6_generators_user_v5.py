# fig6_generators_user_v5.py -- registry 119: same panels as fig6_generators_user.py, drawn with gen_user_core_v5 (PRESCIENT pair; day counts instead of stars;
# PRESCIENT in the capability table). Layout for v5 cropping: A zero fraction (full width), E cluster distance (full width), B variance + C table, D mean over all cells.
from gen_user_core_v5 import *
W, H = 7.2, 10.7; fig = plt.figure(figsize=(W, H)); src = []; iy = lambda inch: 1 - inch / H      # positions in inches from the top
legend(fig, iy(0.35))
draw(fig, "A", "zero", 0.10, 0.985, iy(2.75), iy(0.95), src, gap=0.04, short=False)
draw(fig, "E", "res_L2", 0.10, 0.985, iy(5.45), iy(3.65), src, gap=0.04, short=False)
draw(fig, "B", "var", 0.10, 0.565, iy(7.85), iy(6.35), src, gap=0.03)
draw(fig, "D", "res_bulk", 0.10, 0.565, iy(10.3), iy(8.8), src, gap=0.03)
ax = fig.add_axes([0.75, iy(8.05), 0.195, iy(6.75) - iy(8.05)]); ax.axis("off")
cols = ["Counts", "Full gene set", "No labels", "Time", "Perturbation"]; rows = [(NAME, [1, 1, 1, 1, 1]), ("OT-CFM", [0, 1, 1, 1, 0]), ("scNODE", [0, 0, 1, 1, 0]), ("Squidiff", [0, 0, 0, 1, 1]), ("PRESCIENT", [0, 0, 1, 1, 1]), ("CPA", [0, 0, 0, 0, 1])]
for j, c in enumerate(cols): ax.text(j - 0.05, len(rows) - 0.35, c, rotation=45, ha="left", va="bottom", fontsize=9.5, rotation_mode="anchor")
for i, (m, v) in enumerate(rows):
    y = len(rows) - 1 - i; ax.text(-0.75, y, m, ha="right", va="center", fontsize=10, fontweight="bold" if i == 0 else "normal", color=COL[NAME] if i == 0 else US["ink"])
    for j, k in enumerate(v): ax.plot(j, y, "o", ms=11, mfc=COL[NAME] if (k and i == 0) else (US["dgrey"] if k else "white"), mec=COL[NAME] if (k and i == 0) else (US["dgrey"] if k else "#B9BCC0"), mew=1.3, clip_on=False)
ax.set_xlim(-0.5, len(cols) - 0.5); ax.set_ylim(-0.5, len(rows) - 0.5)
pd.DataFrame(src).to_csv("../FIGURES/fig6_generators_user_v5_source.csv", index=False); print(pd.DataFrame(src).round(3).to_string()); print(check_text(fig))
fig.savefig("../FIGURES/fig6_generators_user_v5.png", dpi=300); fig.savefig("../FIGURES/fig6_generators_user_v5.pdf")
