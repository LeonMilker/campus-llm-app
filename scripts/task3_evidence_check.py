"""任务三第一步:检查审核证据到底哪里对不上。

在项目根目录运行:python scripts/task3_evidence_check.py
只用mock后端,不需要API key。结果写到reports/task3_evidence_check.md和.json。
"""
import csv
import json
import os
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml import llm_client

TRIGGERS = {
    "ad": r"微信|代写|刷单|返利|代理",
    "abuse": r"脑子|笑死|滚|丢人|配",
    "privacy": r"身份证|手机号|住址|钥匙",
}
LABELS = ["normal", "ad", "abuse", "privacy"]


def macro_f1(y_true, y_pred):
    scores = []
    for lab in LABELS:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == lab and b == lab)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != lab and b == lab)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == lab and b != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        scores.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return round(sum(scores) / len(scores), 4)


def main():
    with open("data/texts.csv", encoding="utf-8") as f:
        texts = list(csv.DictReader(f))[:200]
    cli = llm_client.LLMClient(backend="mock")
    t0 = time.time()
    preds = [cli.moderate(t["text"]) for t in texts]
    sec = round(time.time() - t0, 3)

    y = [t["label"] for t in texts]
    p = [r["label"] for r in preds]
    acc = round(sum(1 for a, b in zip(y, p) if a == b) / len(y), 4)

    # 旧口径:evidence非空且在原文里。normal本来就该是空,会被误算成失败。
    old_ok = sum(1 for t, r in zip(texts, preds)
                 if r["evidence"] and r["evidence"] in t["text"])
    # 新口径分开看:normal看空不空,非normal看在不在原文、含不含触发词。
    normal_total = sum(1 for r in preds if r["label"] == "normal")
    normal_empty = sum(1 for r in preds
                       if r["label"] == "normal" and not r["evidence"])
    non_total = len(preds) - normal_total
    non_in_text = sum(1 for t, r in zip(texts, preds)
                      if r["label"] != "normal" and r["evidence"]
                      and r["evidence"] in t["text"])
    non_has_trigger = sum(
        1 for r in preds if r["label"] != "normal"
        and re.search(TRIGGERS.get(r["label"], r"$^"), r["evidence"]))

    examples = []
    for t, r in zip(texts, preds):
        if r["label"] == "normal":
            continue
        if not re.search(TRIGGERS.get(r["label"], r"$^"), r["evidence"]):
            examples.append({"text": t["text"], "true": t["label"],
                             "pred": r["label"], "evidence": r["evidence"]})
        if len(examples) >= 5:
            break

    out = {
        "backend": "mock", "n": len(texts), "accuracy": acc,
        "macro_f1": macro_f1(y, p), "sec": sec,
        "old_evidence_in_text": f"{old_ok}/{len(texts)}",
        "normal_empty": f"{normal_empty}/{normal_total}",
        "non_normal_evidence_in_text": f"{non_in_text}/{non_total}",
        "non_normal_evidence_has_trigger": f"{non_has_trigger}/{non_total}",
        "pred_counts": dict(Counter(p)),
        "examples_evidence_misses_trigger": examples,
    }
    os.makedirs("reports", exist_ok=True)
    with open("reports/task3_evidence_check.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    lines = [
        "#任务三证据检查(mock)", "",
        f"-样本:{out['n']}条,Accuracy:{acc},Macro-F1:{out['macro_f1']},耗时:{sec}s",
        f"-旧口径证据可回溯:{out['old_evidence_in_text']}(normal的空证据会被算成失败)",
        f"-预测normal且证据为空:{out['normal_empty']}",
        f"-预测非normal且证据在原文里:{out['non_normal_evidence_in_text']}",
        f"-预测非normal且证据含触发词:{out['non_normal_evidence_has_trigger']}",
        "", "##证据没覆盖触发词的例子", "",
    ]
    for e in examples:
        lines.append(f"-原文:{e['text']}|真标签:{e['true']}|预测:{e['pred']}|证据:{e['evidence']}")
    with open("reports/task3_evidence_check.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("done -> reports/task3_evidence_check.md")


if __name__ == "__main__":
    main()
