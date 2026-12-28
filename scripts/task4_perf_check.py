"""任务四：测推荐接口冷调用和缓存命中的耗时。"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import main as M  # noqa: E402

M._warm()
users = [u["user_id"] for u in M.DATA["users"][:50]]


def bench(clear_each):
    times = []
    for uid in users:
        if clear_each:
            M.ENGINE["cache"].clear()
        t0 = time.perf_counter()
        M.recommend(uid, 10)
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {
        "mean_ms": round(float(times.mean()), 3),
        "p50_ms": round(float(np.percentile(times, 50)), 3),
        "p95_ms": round(float(np.percentile(times, 95)), 3),
        "max_ms": round(float(times.max()), 3),
    }


cold = bench(clear_each=True)
M.ENGINE["cache"].clear()
for uid in users:
    M.recommend(uid, 10)
warm = bench(clear_each=False)

result = {"users": len(users), "cold_no_cache": cold, "warm_cache_hit": warm}
lines = [
    "#任务四推荐接口耗时检查",
    "",
    "时间：2026-12-28；命令：python scripts/task4_perf_check.py",
    "",
    f"测了{len(users)}个用户，每人推荐10条。",
    f"冷调用（每次清缓存）：平均{cold['mean_ms']}ms，P50为{cold['p50_ms']}ms，P95为{cold['p95_ms']}ms，最大{cold['max_ms']}ms。",
    f"缓存命中：平均{warm['mean_ms']}ms，P50为{warm['p50_ms']}ms，P95为{warm['p95_ms']}ms，最大{warm['max_ms']}ms。",
    "",
    "冷调用慢主要因为每次都要重新算一遍全体用户的评分矩阵，还要逐条生成推荐理由；缓存命中直接返回存好的结果。",
]
os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
with open(os.path.join(ROOT, "reports", "task4_perf_check.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(ROOT, "reports", "task4_perf_check.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("\n".join(lines))
print("done -> reports/task4_perf_check.md")
