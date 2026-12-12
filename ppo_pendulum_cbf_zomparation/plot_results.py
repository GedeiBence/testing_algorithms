# ==================== plot_results.py ====================
import os
import numpy as np
import matplotlib.pyplot as plt

script_dir = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(script_dir, "logs")

modes = ["nominal", "reward", "filter", "dual"]
colors = {"nominal": "tab:blue", "reward": "tab:orange",
          "filter": "tab:green", "dual": "tab:red"}

def moving_average(x, window=50):
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window)/window, mode="valid")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for mode in modes:
    path = os.path.join(log_dir, f"{mode}.npz")
    if not os.path.exists(path):
        print(f"Missing: {path}")
        continue
    data = np.load(path)
    steps = data["steps"]
    rew_ma = moving_average(data["rewards"], window=50)
    steps_ma = steps[:len(rew_ma)] if len(steps) >= len(rew_ma) else steps

    axes[0].plot(steps_ma, rew_ma, color=colors[mode], label=mode, alpha=0.9)
    axes[1].plot(steps, np.cumsum(data["collisions"]), color=colors[mode], label=mode, alpha=0.75)

axes[0].set_title("Episode Reward (moving avg 50)")
axes[1].set_title("Cumulative Collisions")
for ax in axes:
    ax.legend()
    ax.grid(True)
    ax.set_xlabel("Steps")

plt.tight_layout()
out = os.path.join(log_dir, "comparison.png")
plt.savefig(out, dpi=150)
print(f"Saved: {out}")
plt.show()