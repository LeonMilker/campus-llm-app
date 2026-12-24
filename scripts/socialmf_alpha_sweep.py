"""任务二：SocialMF的alpha扫描（修正方向前）。"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from ml.data import load_all, build_matrix, social_edges
from ml.recommend import SocialMF
from ml.recommend import precision_at_k, recall_at_k, cold_start_users


def leave_out(R, ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    return Rtr, Rte


data = load_all(os.path.join(ROOT, "data"))
R = build_matrix(data["inter"], len(data["users"]), len(data["items"]))
Rtr, Rte = leave_out(R)
W = np.zeros((len(data["users"]), len(data["users"])), dtype=np.float32)
for a, b, w in social_edges(data["social"], len(data["users"])):
    W[a, b] = W[b, a] = w

rows = []
for alpha in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    t0 = time.time()
    model = SocialMF(k=16, epochs=40, alpha=alpha, seed=42).fit(Rtr, W)
    S = model.score(Rtr)
    cp, nc = cold_start_users(Rtr, Rte, S, 10)
    row = {
        "alpha": alpha,
        "p@10": round(precision_at_k(Rtr, Rte, S, 10), 4),
        "r@10": round(recall_at_k(Rtr, Rte, S, 10), 4),
        "cold_p@10": round(cp, 4),
        "cold_users": nc,
        "sec": round(time.time() - t0, 1),
    }
    rows.append(row)
    print(row)

lines = [
    "# SocialMF的alpha扫描（修正方向前）",
    "",
    "时间：2026-12-24；命令：python scripts/socialmf_alpha_sweep.py",
    "划分：每用户留出20%交互作测试集，种子42；训练40轮，只改变alpha。",
    "",
    "| alpha | P@10 | R@10 | 冷启动P@10 | 冷启动用户数 | 耗时(s) |",
    "|---|---|---|---|---|---|",
] + [
    f"| {r['alpha']} | {r['p@10']} | {r['r@10']} | {r['cold_p@10']} | {r['cold_users']} | {r['sec']} |"
    for r in rows
]
with open(os.path.join(ROOT, "reports", "socialmf_alpha_before.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(ROOT, "reports", "socialmf_alpha_before.json"), "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=2)
print("结果已保存到reports/socialmf_alpha_before.md和.json")
