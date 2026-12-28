"""检查推荐候选过滤条件是否与注释一致。"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ml.data import load_all, build_matrix

data = load_all(os.path.join(ROOT, "data"))
R = build_matrix(data["inter"], len(data["users"]), len(data["items"]))

user_id = "u0122"
i = int(user_id[1:]) - 1
interacted = [j for j in range(R.shape[1]) if R[i, j] > 0]
unread = [j for j in range(R.shape[1]) if R[i, j] == 0]

lines = [
    "# 推荐候选过滤检查",
    "",
    "时间：2026-12-24；命令：python scripts/check_recommend_candidates.py",
    "",
    f"检查用户：{user_id}",
    f"物品总数：{R.shape[1]}",
    f"已交互物品数：{len(interacted)}",
    f"未读物品数：{len(unread)}",
    "已交互物品：" + "、".join(f"i{j + 1:04d}" for j in interacted),
    "",
    "app/main.py第79行当前条件是R[i, j] > 0，候选只会从已交互物品里选。",
    "注释要求只保留未读候选，所以条件应改为R[i, j] == 0。",
]
out = os.path.join(ROOT, "reports", "recommend_candidate_check.md")
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
print("结果已保存到reports/recommend_candidate_check.md")
