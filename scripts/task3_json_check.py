"""任务三第二步:检查JSON字段校验和解析失败重试。

在项目根目录运行:python scripts/task3_json_check.py
不用真实API:脚本用预设的模型回复,专门喂坏JSON看moderate怎么处理。
结果写到reports/task3_json_check.md和.json。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml import llm_client

TEXT = "加我微信代写论文,价格好谈"
VALID = '{"label":"ad","confidence":0.9,"evidence":"微信代写"}'


class FakeClient(llm_client.LLMClient):
    """按顺序返回预设回复,模拟模型第一次答错、重试后答对。"""

    def __init__(self, replies):
        super().__init__(backend="mock")
        self.replies = list(replies)
        self.chat_calls = 0

    def chat(self, messages, temperature=0.2, max_tokens=512):
        self.chat_calls += 1
        if self.replies:
            return self.replies.pop(0)
        return "还是没有JSON"


# 每组:名称、模型依次返回什么、期望label、期望调用次数、期望parse_failed
CASES = [
    ("正常JSON", [VALID], "ad", 1, False),
    ("带Markdown代码块", ["```json\n" + VALID + "\n```"], "ad", 1, False),
    ("label不在四类里,重试后正常",
     ['{"label":"spam","confidence":0.9,"evidence":"微信"}', VALID],
     "ad", 2, False),
    ("confidence大于1,重试后正常",
     ['{"label":"ad","confidence":1.8,"evidence":"微信"}', VALID],
     "ad", 2, False),
    ("confidence是文字,重试后正常",
     ['{"label":"ad","confidence":"high","evidence":"微信"}', VALID],
     "ad", 2, False),
    ("缺confidence,重试后正常",
     ['{"label":"ad","evidence":"微信"}', VALID],
     "ad", 2, False),
    ("完全不是JSON,重试后正常",
     ["这条应该是广告", VALID],
     "ad", 2, False),
    ("两次都不是JSON,不能假装normal",
     ["这条应该是广告", "还是判断不了"],
     "normal", 2, True),
]


def main():
    rows = []
    for name, replies, want_label, want_calls, want_failed in CASES:
        cli = FakeClient(replies)
        try:
            result = cli.moderate(TEXT)
            error = ""
        except Exception as exc:  # 抛异常也记下来,不让脚本中断
            result = {}
            error = f"{type(exc).__name__}: {exc}"
        got_failed = bool(result.get("parse_failed", False))
        ok = (result.get("label") == want_label
              and cli.chat_calls == want_calls
              and got_failed == want_failed
              and not error)
        rows.append({
            "case": name,
            "ok": ok,
            "want_label": want_label,
            "got_label": result.get("label"),
            "want_calls": want_calls,
            "got_calls": cli.chat_calls,
            "want_parse_failed": want_failed,
            "got_parse_failed": got_failed,
            "result": result,
            "error": error,
        })

    passed = sum(1 for r in rows if r["ok"])
    out = {"passed": f"{passed}/{len(rows)}", "cases": rows}
    os.makedirs("reports", exist_ok=True)
    with open("reports/task3_json_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    lines = [
        "#任务三JSON校验检查", "",
        f"-通过:{passed}/{len(rows)}",
        "-口径:label只能是normal/ad/abuse/privacy,confidence必须是0到1的数字,"
        "字段不对或解析失败要重试1次,两次都失败要标记parse_failed,不能直接当normal。", "",
    ]
    for r in rows:
        mark = "通过" if r["ok"] else "没通过"
        lines.append(
            f"-{mark}:{r['case']}|得到label={r['got_label']},"
            f"调用{r['got_calls']}次,parse_failed={r['got_parse_failed']}")
    with open("reports/task3_json_check.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print("done -> reports/task3_json_check.md")


if __name__ == "__main__":
    main()
