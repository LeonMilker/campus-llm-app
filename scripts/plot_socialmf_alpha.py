"""任务二：画SocialMF修正前后的alpha对比图。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def load(name):
    with open(os.path.join(ROOT, "reports", name), encoding="utf-8") as f:
        return json.load(f)

before = load("socialmf_alpha_before.json")
after = load("socialmf_alpha_after.json")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, key, title in [(axes[0], "p@10", "P@10"), (axes[1], "cold_p@10", "冷启动P@10")]:
    ax.plot([r["alpha"] for r in before], [r[key] for r in before], "o-", label="修正前")
    ax.plot([r["alpha"] for r in after], [r[key] for r in after], "s-", label="修正后")
    ax.set_xlabel("alpha（社交正则强度）")
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
fig.tight_layout()
out = os.path.join(ROOT, "reports", "figures", "socialmf_alpha_before_after.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200)
print("图已保存到reports/figures/socialmf_alpha_before_after.png")
