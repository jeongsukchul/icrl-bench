"""Render saved evaluation rollouts of the original-protocol runs side by side (same held-out task, same seed).
usage: orig_video.py <folder with <method>-<env>.pkl> <env> <out.mp4> method:label ...
The task shown is the held-out task on which every listed method is closest to its own mean 40-episode return.
"""
import pickle, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.patches import Circle, Rectangle

folder, env, out = sys.argv[1:4]
arms = [a.split(":") for a in sys.argv[4:]]
nav = "navigation" in env
H = 20 if nav else 100
if nav:
    g = np.array([[np.cos(a), np.sin(a)] for a in np.linspace(0, np.pi, 100)]); np.random.RandomState(0).shuffle(g); goals = np.tile(g[80:], (5, 1))
    shown, skip, fps = [1, 2, 3, 5, 10, 20, 40], 1, 10
else:
    g = np.array([[i, j] for i in range(10) for j in range(10)]); np.random.RandomState(0).shuffle(g); goals = np.tile(g[80:], (5, 1))
    shown, skip, fps = [1, 2, 5, 10, 40], 2, 15
data = {m.strip("*"): pickle.load(open(f"{folder}/{m.strip('*')}-{env}.pkl", "rb")) for m, _ in arms}
tot = {m: d["rewards"].sum(1) for m, d in data.items()}
task = int(np.argmin(sum(np.abs(t - t.mean()) / (t.std() + 1e-6) for t in tot.values())))  # every method closest to its own mean
goal = goals[task]
print("task", task, "goal", goal, {m: float(d["rewards"][task].sum()) for m, d in data.items()}, {m: float(d["rewards"].sum(1).mean()) for m, d in data.items()})
ink, colors = "#1F2328", {"truez": "#B4531A", "asteroid": "#6B7280", "pointz": "#6D5BD0", "frozen": "#2F7D5B"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
fig, axes = plt.subplots(1, len(arms), figsize=(5.2 * len(arms), 5.9), dpi=100)
fig.patch.set_facecolor("#FCFCFA")
fig.subplots_adjust(left=0.02, right=0.98, top=0.80, bottom=0.10, wspace=0.06)
head = fig.text(0.5, 0.94, "", ha="center", fontsize=22, color=ink)
art = []
for ax, (m, label) in zip(axes, arms):
    m = m.strip("*"); c = colors[m]
    ax.set_facecolor("white"); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for s in ax.spines.values(): s.set_color("#C9CCD1")
    ax.set_title(label, fontsize=18, color=c, fontweight="bold", pad=10)
    if nav:
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-0.45, 1.3)
        ax.add_patch(Circle(goal, 0.2, color="#2F9E5B", alpha=0.25, lw=0)); ax.plot(*goal, marker="*", ms=16, color="#2F9E5B")
        ax.plot(0, 0, marker="o", ms=6, color=ink)
    else:
        ax.set_xlim(-0.5, 9.5); ax.set_ylim(-0.5, 9.5)
        for k in range(11): ax.plot([k - .5, k - .5], [-.5, 9.5], color="#E5E7EB", lw=1); ax.plot([-.5, 9.5], [k - .5, k - .5], color="#E5E7EB", lw=1)
        ax.add_patch(Rectangle(goal - 0.5, 1, 1, color="#2F9E5B", alpha=0.35, lw=0))
    old, = ax.plot([], [], color=c, alpha=0.18, lw=1.5)
    line, = ax.plot([], [], color=c, lw=3, solid_capstyle="round")
    dot, = ax.plot([], [], marker="o", ms=11, color=c, markeredgecolor="white")
    txt = ax.text(0.5, -0.07, "", transform=ax.transAxes, ha="center", fontsize=16, color=ink)
    art.append((m, old, line, dot, txt))
w = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
with w.saving(fig, out, 100):
    for e in shown:
        for t in list(range(skip, H + 1, skip)) + [H] * (fps // 2):
            head.set_text(f"{'Navigation' if nav else 'Darkroom'} · same hidden goal · episode {e} of 40")
            for m, old, line, dot, txt in art:
                d = data[m]; s = d["states"][task].reshape(40, H, 2); r = d["rewards"][task].reshape(40, H)
                path = s[e - 1, :t]
                prev = np.concatenate([np.vstack([s[k, :], [[np.nan, np.nan]]]) for k in range(max(0, e - 4), e - 1)]) if e > 1 else np.zeros((0, 2))
                old.set_data(prev[:, 0], prev[:, 1]); line.set_data(path[:, 0], path[:, 1]); dot.set_data([path[-1, 0]], [path[-1, 1]])
                txt.set_text(f"episode {r[e - 1, :t].sum():.0f} / {H}  ·  40-episode total {r.sum():.0f}")
            w.grab_frame()
print("saved", out)
