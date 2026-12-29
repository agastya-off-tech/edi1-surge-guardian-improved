import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from baseline.fixed_threshold import evaluate_fixed_threshold

DATA_CSV = os.path.join("data", "edi1_training_dataset_cleaned.csv")
MODEL_PATH = os.path.join("ml", "window_model.joblib")
SUMMARY_CSV = os.path.join("data", "model_comparison_summary.csv")
CHART_PNG = os.path.join("data", "fixed_vs_ml_comparison.png")

FEATURES = [
    "rps",
    "ip_entropy",
    "url_entropy",
    "iat_cv",
    "max_ip_share",
    "error_rate",
]


def load_or_train_ml_model(X_train, y_train):
    if os.path.exists(MODEL_PATH):
        bundle = joblib.load(MODEL_PATH)
        return bundle["model"]

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=8,
        random_state=42,
    )
    model.fit(X_train, y_train)
    os.makedirs("ml", exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES}, MODEL_PATH)
    return model


def run_benchmark(threshold=200.0):
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(
            f"Missing {DATA_CSV}. Place edi1_training_dataset_cleaned.csv in data/."
        )

    df = pd.read_csv(DATA_CSV)
    X = df[FEATURES]
    y = df["label"]  # 0=Normal, 1=Flash_Crowd, 2=DDoS_Attack

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 1. Evaluate Fixed-Threshold Baseline on the held-out test set
    # Binary alert: BLOCK_EXCESS (1) vs ALLOW (0)
    ft_blocked = np.array([
        1 if evaluate_fixed_threshold(rps, threshold=threshold)["decision"] == "BLOCK_EXCESS" else 0
        for rps in X_test["rps"]
    ])

    # True binary attack indicator (1 = DDoS_Attack, 0 = Normal or Flash_Crowd)
    y_true_attack = (y_test.values == 2).astype(int)
    flash_mask = y_test.values == 1
    ddos_mask = y_test.values == 2

    ft_attack_acc = accuracy_score(y_true_attack, ft_blocked) * 100.0
    ft_flash_fpr = ft_blocked[flash_mask].mean() * 100.0
    ft_ddos_recall = ft_blocked[ddos_mask].mean() * 100.0
    ft_flash_saved = 100.0 - ft_flash_fpr

    # 2. Evaluate Adaptive ML Model (Random Forest) on the exact same test set
    model = load_or_train_ml_model(X_train, y_train)
    ml_preds = model.predict(X_test)
    ml_blocked = (ml_preds == 2).astype(int)

    ml_3class_acc = accuracy_score(y_test.values, ml_preds) * 100.0
    ml_attack_acc = accuracy_score(y_true_attack, ml_blocked) * 100.0
    ml_flash_fpr = ml_blocked[flash_mask].mean() * 100.0
    ml_ddos_recall = ml_blocked[ddos_mask].mean() * 100.0
    ml_flash_saved = 100.0 - ml_flash_fpr

    summary = pd.DataFrame([
        {
            "System": f"Fixed Threshold ({int(threshold)} RPS)",
            "Attack_vs_Benign_Acc_%": round(ft_attack_acc, 2),
            "Flash_Crowd_FPR_%": round(ft_flash_fpr, 2),
            "Flash_Crowd_Saved_%": round(ft_flash_saved, 2),
            "DDoS_Detection_Rate_%": round(ft_ddos_recall, 2),
        },
        {
            "System": "Adaptive ML (Random Forest)",
            "Attack_vs_Benign_Acc_%": round(ml_attack_acc, 2),
            "Flash_Crowd_FPR_%": round(ml_flash_fpr, 2),
            "Flash_Crowd_Saved_%": round(ml_flash_saved, 2),
            "DDoS_Detection_Rate_%": round(ml_ddos_recall, 2),
        },
    ])

    os.makedirs("data", exist_ok=True)
    summary.to_csv(SUMMARY_CSV, index=False)

    print("\n=== EDI-1 Benchmark: Fixed Threshold vs. Adaptive ML (600 Test Windows) ===")
    print(summary.to_string(index=False))
    print(f"\nAdaptive ML Full 3-Class Accuracy: {ml_3class_acc:.2f}%")
    print(f"Saved table -> {SUMMARY_CSV}")

    # Export side-by-side comparison bar chart
    metrics = ["Flash_Crowd_FPR_%", "Flash_Crowd_Saved_%", "DDoS_Detection_Rate_%"]
    labels = [
        "Flash Crowds Wrongly\nBlocked (Lower = Better)",
        "Legitimate Flash Crowds\nServed (Higher = Better)",
        "DDoS Attacks Detected\n(Higher = Better)",
    ]
    ft_vals = [ft_flash_fpr, ft_flash_saved, ft_ddos_recall]
    ml_vals = [ml_flash_fpr, ml_flash_saved, ml_ddos_recall]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - width / 2, ft_vals, width, label=f"Fixed Threshold ({int(threshold)} RPS)", color="#dc2626")
    b2 = ax.bar(x + width / 2, ml_vals, width, label="Adaptive ML (Random Forest)", color="#0f4c5c")

    ax.set_ylabel("Percentage (%)")
    ax.set_title("Fixed-Threshold Baseline vs. Adaptive ML Performance")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(CHART_PNG, dpi=180)
    print(f"Saved chart -> {CHART_PNG}")


if __name__ == "__main__":
    run_benchmark(threshold=200.0)