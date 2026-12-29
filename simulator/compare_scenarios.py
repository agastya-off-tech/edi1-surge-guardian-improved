"""Run three bounded local scenarios and save their behavioral + ML vs. Static comparison."""
import csv
import time
from pathlib import Path

import requests
from simulator.traffic_controller import BASE_URL, run_ddos, run_flash_crowd, run_normal

METRICS = [
    "rps", "ip_entropy", "url_entropy", "iat_cv", "max_ip_share",
    "error_rate", "request_count", "prediction", "recommended_action", "static_decision",
]


def main():
    try:
        requests.get(BASE_URL + "/health", timeout=3).raise_for_status()
    except requests.RequestException:
        print("Backend is not running. Start it in another terminal first:")
        print("uv run uvicorn backend.server:app --host 127.0.0.1 --port 8000")
        return

    scenarios = [("Normal", run_normal), ("Flash_Crowd", run_flash_crowd), ("DDoS_Attack", run_ddos)]
    rows = []

    for name, runner in scenarios:
        print(f"\nWaiting 6 seconds for a clean 5-second metrics window before {name}...")
        time.sleep(6)
        print(f"Running {name}...")
        outcomes = runner()
        time.sleep(0.2)
        response = requests.get(BASE_URL + "/metrics/latest", timeout=5)
        response.raise_for_status()
        metrics = response.json()
        rows.append({
            "scenario": name,
            "rps": metrics.get("rps", 0.0),
            "ip_entropy": metrics.get("ip_entropy", 0.0),
            "url_entropy": metrics.get("url_entropy", 0.0),
            "iat_cv": metrics.get("iat_cv", 0.0),
            "max_ip_share": metrics.get("max_ip_share", 0.0),
            "error_rate": metrics.get("error_rate", 0.0),
            "request_count": metrics.get("request_count", 0),
            "prediction": metrics.get("prediction", "Unknown"),
            "recommended_action": metrics.get("recommended_action", "Unknown"),
            "static_decision": metrics.get("fixed_threshold", {}).get("decision", "Unknown"),
        })
        print(f"Finished {name}: {len(outcomes)} requests attempted")

    Path("data").mkdir(exist_ok=True)
    output = Path("data/scenario_comparison.csv")
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["scenario"] + METRICS)
        writer.writeheader()
        writer.writerows(rows)

    print("\nLIVE SCENARIO COMPARISON (ML vs. STATIC 120 RPS BASELINE)")
    print("-" * 124)
    print(
        f"{'Scenario':<14}{'RPS':>8}{'IP Ent':>9}{'URL Ent':>9}{'IAT CV':>8}"
        f"{'MaxIP':>8}{'ML Pred':>14}{'ML Action':>30}{'Static 120':>14}"
    )
    print("-" * 124)
    for row in rows:
        print(
            f"{row['scenario']:<14}{row['rps']:>8.1f}{row['ip_entropy']:>9.2f}"
            f"{row['url_entropy']:>9.2f}{row['iat_cv']:>8.2f}{row['max_ip_share']:>8.3f}"
            f"{row['prediction']:>14}{row['recommended_action']:>30}{row['static_decision']:>14}"
        )
    print("-" * 124)
    print(f"Saved table data to {output}")

    try:
        import matplotlib.pyplot as plt
        for metric in ["rps", "ip_entropy", "url_entropy", "iat_cv", "max_ip_share", "error_rate"]:
            plt.figure(figsize=(5.5, 3.5))
            plt.bar([row["scenario"] for row in rows], [row[metric] for row in rows])
            plt.title(f"Live Scenario Comparison: {metric}")
            plt.ylabel(metric)
            plt.xlabel("Traffic Scenario")
            plt.tight_layout()
            plt.savefig(f"data/{metric}_comparison.png", dpi=150)
            plt.close()
        print("Saved six metric comparison graphs in data/.")
    except ImportError:
        print("matplotlib not installed; CSV table was still saved.")


if __name__ == "__main__":
    main()
