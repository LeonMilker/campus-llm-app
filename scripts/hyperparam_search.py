"""任务一：逻辑回归与 K-Means 超参数搜索。

运行（在 campus_llm_app 目录下）：
    python scripts/hyperparam_search.py

输出：
    reports/hyperparam_logreg.csv
    reports/hyperparam_kmeans.csv
    reports/hyperparam_summary.json
    reports/hyperparam_search.md
    reports/figures/*.png
"""
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import cluster  # noqa: E402
import data as D  # noqa: E402
import supervised as SV  # noqa: E402

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SEED = 7

plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def metrics(y_true, y_pred):
    """计算 Accuracy 和 Macro-F1。"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    f1s = []
    for c in sorted(set(y_true.tolist())):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return {
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
    }


def stratified_split(y, seed=SEED):
    """按标签分层划分训练/验证/测试集，比例约为 60%/20%/20%。"""
    rng = np.random.default_rng(seed)
    train, valid, test = [], [], []
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_train = int(round(len(idx) * 0.6))
        n_valid = int(round(len(idx) * 0.2))
        train.extend(idx[:n_train].tolist())
        valid.extend(idx[n_train:n_train + n_valid].tolist())
        test.extend(idx[n_train + n_valid:].tolist())
    return np.array(train), np.array(valid), np.array(test)


def build_text_features(texts, train_idx):
    """只用训练集建字表，避免验证/测试集信息提前进入特征。"""
    labels = sorted({t["label"] for t in texts})
    vocab = {
        ch: i
        for i, ch in enumerate(sorted({c for i in train_idx for c in texts[i]["text"]}))
    }
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        for c in t["text"]:
            if c in vocab:
                X[i, vocab[c]] += 1.0
    y = np.array([labels.index(t["label"]) for t in texts])
    return X, y, vocab, labels


def cross_entropy(model, X, y):
    p = np.clip(model.predict_proba(X), 1e-12, 1.0)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def search_logreg(data):
    texts = data["texts"]
    # 先按标签划分，再只用训练集建字表。
    labels_tmp = sorted({t["label"] for t in texts})
    y_tmp = np.array([labels_tmp.index(t["label"]) for t in texts])
    tr, va, te = stratified_split(y_tmp)
    X, y, vocab, labels = build_text_features(texts, tr)

    lr_values = [0.05, 0.1, 0.2, 0.5, 1.0]
    l2_values = [0.0, 0.0001, 0.001, 0.01, 0.1, 1.0]
    rows = []

    for lr in lr_values:
        for l2 in l2_values:
            start = time.time()
            model = SV.LogisticRegression(lr=lr, l2=l2, epochs=400).fit(X[tr], y[tr])
            train_m = metrics(y[tr], model.predict(X[tr]))
            valid_m = metrics(y[va], model.predict(X[va]))
            rows.append({
                "lr": lr,
                "l2": l2,
                "epochs": 400,
                "train_accuracy": train_m["accuracy"],
                "train_macro_f1": train_m["macro_f1"],
                "valid_accuracy": valid_m["accuracy"],
                "valid_macro_f1": valid_m["macro_f1"],
                "weight_norm": round(float(np.linalg.norm(model.w_)), 4),
                "sec": round(time.time() - start, 3),
            })
            print(f"logreg lr={lr:g} l2={l2:g} valid_macro_f1={valid_m['macro_f1']:.4f}")

    # 验证集 Macro-F1 优先；同分时选权重范数更小的一组，模型更稳。
    ranked = sorted(rows, key=lambda r: (-r["valid_macro_f1"], r["weight_norm"], r["lr"]))
    best = ranked[0]

    # 选定参数后，才在测试集上测一次。
    final_model = SV.LogisticRegression(
        lr=best["lr"], l2=best["l2"], epochs=best["epochs"]
    ).fit(X[tr], y[tr])
    test_m = metrics(y[te], final_model.predict(X[te]))

    # 用不同训练轮数看收敛过程。
    checkpoints = [10, 20, 40, 80, 120, 200, 300, 400, 600, 800]
    convergence = []
    for epochs in checkpoints:
        model = SV.LogisticRegression(
            lr=best["lr"], l2=best["l2"], epochs=epochs
        ).fit(X[tr], y[tr])
        convergence.append({
            "epochs": epochs,
            "train_loss": round(cross_entropy(model, X[tr], y[tr]), 4),
            "valid_loss": round(cross_entropy(model, X[va], y[va]), 4),
            "valid_macro_f1": metrics(y[va], model.predict(X[va]))["macro_f1"],
        })

    return {
        "labels": labels,
        "vocab_size": len(vocab),
        "split": {"train": len(tr), "valid": len(va), "test": len(te), "seed": SEED},
        "grid": {"lr": lr_values, "l2": l2_values, "epochs": 400},
        "rows": rows,
        "ranked_top10": ranked[:10],
        "selected": best,
        "test_once": test_m,
        "convergence": convergence,
    }


def kmeans_history(X, k, seed=42, iters=100):
    """记录每轮 inertia，用来画 K-Means 收敛曲线。"""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    centers = X[rng.choice(len(X), k, replace=False)].copy()
    labels = np.full(len(X), -1, dtype=int)
    history = []
    for _ in range(iters):
        dist2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist2.argmin(axis=1)
        inertia = float(((X - centers[new_labels]) ** 2).sum())
        history.append(round(inertia, 4))
        if np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        for j in range(k):
            if (labels == j).any():
                centers[j] = X[labels == j].mean(axis=0)
    return history


def search_kmeans(data):
    R = D.build_matrix(data["inter"], len(data["users"]), len(data["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    rows = []

    for k in range(2, 11):
        for seed in [0, 1, 42]:
            start = time.time()
            labels, _, inertia = cluster.kmeans(X, k, seed=seed)
            sizes = np.bincount(labels, minlength=k)
            rows.append({
                "k": k,
                "seed": seed,
                "silhouette": round(float(cluster.silhouette(X, labels)), 4),
                "inertia": round(float(inertia), 4),
                "min_cluster_size": int(sizes.min()),
                "max_cluster_size": int(sizes.max()),
                "cluster_sizes": " ".join(str(int(x)) for x in sizes),
                "sec": round(time.time() - start, 3),
            })
            print(f"kmeans k={k} seed={seed} silhouette={rows[-1]['silhouette']:.4f}")

    summary = []
    for k in range(2, 11):
        part = [r for r in rows if r["k"] == k]
        sil = np.array([r["silhouette"] for r in part], dtype=float)
        inertia = np.array([r["inertia"] for r in part], dtype=float)
        summary.append({
            "k": k,
            "silhouette_mean": round(float(sil.mean()), 4),
            "silhouette_std": round(float(sil.std()), 4),
            "inertia_mean": round(float(inertia.mean()), 4),
            "inertia_std": round(float(inertia.std()), 4),
        })

    selected = max(summary, key=lambda r: r["silhouette_mean"])
    history = kmeans_history(X, selected["k"], seed=42)
    return {"rows": rows, "summary": summary, "selected": selected, "history": history}


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_plots(logreg, kmeans):
    FIGURES.mkdir(parents=True, exist_ok=True)

    # 逻辑回归参数热力图。
    lr_values = logreg["grid"]["lr"]
    l2_values = logreg["grid"]["l2"]
    score = np.zeros((len(lr_values), len(l2_values)))
    for r in logreg["rows"]:
        score[lr_values.index(r["lr"]), l2_values.index(r["l2"])] = r["valid_macro_f1"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    image = ax.imshow(score, cmap="viridis", vmin=score.min(), vmax=score.max())
    ax.set_xticks(range(len(l2_values)), [f"{x:g}" for x in l2_values])
    ax.set_yticks(range(len(lr_values)), [f"{x:g}" for x in lr_values])
    ax.set_xlabel("L2 正则强度")
    ax.set_ylabel("学习率 lr")
    ax.set_title("逻辑回归验证集 Macro-F1")
    for i in range(len(lr_values)):
        for j in range(len(l2_values)):
            ax.text(j, i, f"{score[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(image, ax=ax, label="Macro-F1")
    fig.tight_layout()
    fig.savefig(FIGURES / "logreg_heatmap.png", dpi=200)
    plt.close(fig)

    # 逻辑回归收敛曲线。
    conv = logreg["convergence"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].plot([r["epochs"] for r in conv], [r["train_loss"] for r in conv], marker="o", label="训练损失")
    axes[0].plot([r["epochs"] for r in conv], [r["valid_loss"] for r in conv], marker="o", label="验证损失")
    axes[0].set_xlabel("训练轮数 epochs")
    axes[0].set_ylabel("交叉熵损失")
    axes[0].set_title("损失收敛")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot([r["epochs"] for r in conv], [r["valid_macro_f1"] for r in conv], marker="o")
    axes[1].set_xlabel("训练轮数 epochs")
    axes[1].set_ylabel("验证集 Macro-F1")
    axes[1].set_title("验证集表现")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "logreg_convergence.png", dpi=200)
    plt.close(fig)

    # K-Means 的 k 曲线。
    summary = kmeans["summary"]
    ks = [r["k"] for r in summary]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.errorbar(
        ks,
        [r["silhouette_mean"] for r in summary],
        yerr=[r["silhouette_std"] for r in summary],
        marker="o",
        capsize=3,
        label="轮廓系数均值±标准差",
    )
    ax1.set_xlabel("簇数 k")
    ax1.set_ylabel("轮廓系数")
    ax1.grid(alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(ks, [r["inertia_mean"] for r in summary], marker="s", color="tab:orange", label="inertia 均值")
    ax2.set_ylabel("inertia")
    ax1.set_title("K-Means：k 与轮廓系数 / inertia")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "kmeans_k_curve.png", dpi=200)
    plt.close(fig)

    # K-Means 收敛曲线。
    history = kmeans["history"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(history) + 1), history, marker="o")
    ax.set_xlabel("迭代轮次")
    ax.set_ylabel("inertia")
    ax.set_title(f"K-Means 收敛曲线（k={kmeans['selected']['k']}, seed=42）")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "kmeans_convergence.png", dpi=200)
    plt.close(fig)


def save_markdown(logreg, kmeans):
    lines = [
        "# 任务一：超参数搜索记录",
        "",
        "## 逻辑回归",
        "",
        f"- 数据划分：训练 {logreg['split']['train']} / 验证 {logreg['split']['valid']} / 测试 {logreg['split']['test']}，随机种子 {SEED}，按标签分层。",
        f"- 字表只用训练集建立，大小 {logreg['vocab_size']}。",
        "- 参数选择只看验证集；测试集在选定参数后只测一次。",
        "",
        "| 排名 | lr | l2 | 验证 Macro-F1 | 权重范数 | 耗时(s) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(logreg["ranked_top10"], 1):
        lines.append(
            f"| {i} | {r['lr']:g} | {r['l2']:g} | {r['valid_macro_f1']:.4f} | "
            f"{r['weight_norm']:.4f} | {r['sec']:.3f} |"
        )
    best = logreg["selected"]
    lines += [
        "",
        f"选定参数：lr={best['lr']:g}，l2={best['l2']:g}，epochs={best['epochs']}。",
        f"测试集结果（只测一次）：Accuracy={logreg['test_once']['accuracy']:.4f}，"
        f"Macro-F1={logreg['test_once']['macro_f1']:.4f}。",
        "",
        "## K-Means",
        "",
        "| k | 轮廓系数均值 | 标准差 | inertia 均值 |",
        "|---:|---:|---:|---:|",
    ]
    for r in kmeans["summary"]:
        lines.append(
            f"| {r['k']} | {r['silhouette_mean']:.4f} | {r['silhouette_std']:.4f} | "
            f"{r['inertia_mean']:.4f} |"
        )
    lines += [
        "",
        f"按三个随机种子的平均轮廓系数，选定 k={kmeans['selected']['k']}。",
        "",
        "## 图",
        "",
        "- `figures/logreg_heatmap.png`",
        "- `figures/logreg_convergence.png`",
        "- `figures/kmeans_k_curve.png`",
        "- `figures/kmeans_convergence.png`",
        "",
    ]
    (REPORTS / "hyperparam_search.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    data = D.load_all(str(ROOT / "data"))

    print("开始逻辑回归网格搜索...")
    logreg = search_logreg(data)
    print("开始 K-Means 搜索...")
    kmeans = search_kmeans(data)

    save_csv(REPORTS / "hyperparam_logreg.csv", logreg["rows"])
    save_csv(REPORTS / "hyperparam_kmeans.csv", kmeans["rows"])
    save_plots(logreg, kmeans)
    save_markdown(logreg, kmeans)

    summary = {
        "protocol": "logreg train/valid/test stratified split; test used once after selection",
        "seed": SEED,
        "logreg": {
            "split": logreg["split"],
            "vocab_size": logreg["vocab_size"],
            "grid": logreg["grid"],
            "selected": logreg["selected"],
            "test_once": logreg["test_once"],
            "top10": logreg["ranked_top10"],
            "convergence": logreg["convergence"],
        },
        "kmeans": {
            "seeds": [0, 1, 42],
            "summary": kmeans["summary"],
            "selected": kmeans["selected"],
            "history_seed42": kmeans["history"],
        },
    }
    (REPORTS / "hyperparam_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("完成。结果在 reports/，图在 reports/figures/")
    print("逻辑回归选定参数:", logreg["selected"])
    print("逻辑回归测试集:", logreg["test_once"])
    print("K-Means 选定 k:", kmeans["selected"])


if __name__ == "__main__":
    main()
