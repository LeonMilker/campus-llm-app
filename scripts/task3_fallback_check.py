"""任务三第三步:检查API失败时是否记录实际后端和降级情况。

在项目根目录运行:python scripts/task3_fallback_check.py
第二组故意连一个不存在的本地地址,模拟API不可用,不需要真实API key。
结果写到reports/task3_fallback_check.md和.json。
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.llm_client import LLMClient

TEXT = "加我微信代写论文,价格好谈"


def main():
    cases = []

    mock = LLMClient(backend="mock")
    result = mock.moderate(TEXT)
    cases.append({
        "case": "直接使用mock",
        "result": result,
        "ok": result.get("label") == "ad"
        and result.get("backend") == "mock"
        and result.get("fallback_used") is False,
    })

    broken = LLMClient(backend="deepseek",
                       base_url="http://127.0.0.1:9/v1",
                       model="deepseek-chat",
                       api_key="EMPTY")
    result = broken.moderate(TEXT)
    cases.append({
        "case": "API连不上,降级到mock",
        "result": result,
        "ok": result.get("label") == "ad"
        and result.get("backend") == "mock"
        and result.get("fallback_used") is True,
    })

    passed = sum(1 for c in cases if c["ok"])
    os.makedirs("reports", exist_ok=True)
    with open("reports/task3_fallback_check.json", "w", encoding="utf-8") as f:
        json.dump({"passed": f"{passed}/{len(cases)}", "cases": cases},
                  f, ensure_ascii=False, indent=2)

    lines = ["#任务三离线降级检查", "",
             f"-通过:{passed}/{len(cases)}",
             "-口径:结果里要写清实际用的backend;API失败降级到mock时fallback_used=True,不能把mock结果记成真实模型结果。", ""]
    for c in cases:
        r = c["result"]
        lines.append(f"-{'通过' if c['ok'] else '没通过'}:{c['case']}|label={r.get('label')},backend={r.get('backend')},fallback_used={r.get('fallback_used')}")
    with open("reports/task3_fallback_check.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines))
    print("done -> reports/task3_fallback_check.md")


if __name__ == "__main__":
    main()
