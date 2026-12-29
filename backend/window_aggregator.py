
from collections import Counter
from math import log2
from statistics import pstdev


# Calculate Shannon entropy
def calc_shannon_entropy(items):

    if not items:
        return 0.0

    counts = Counter(items)
    total = len(items)

    entropy = -sum(
        (count / total) * log2(count / total)
        for count in counts.values()
    )

    return round(entropy, 4)


# Calculate traffic metrics over the last 5 seconds
def compute_window_features(recent_logs, window_seconds=5.0):

    if window_seconds <= 0:
        raise ValueError("window_seconds must be greater than zero")

    recent_logs = list(recent_logs)

    total = len(recent_logs)

    # Return zero values if there are no requests
    if total == 0:
        return {
            "rps": 0.0,
            "ip_entropy": 0.0,
            "url_entropy": 0.0,
            "iat_cv": 0.0,
            "max_ip_share": 0.0,
            "error_rate": 0.0
        }

    # Extract IPs, URLs, timestamps and status codes
    ips = [row["ip"] for row in recent_logs]
    urls = [row["url"] for row in recent_logs]
    times = sorted(row["timestamp"] for row in recent_logs)
    statuses = [row["status"] for row in recent_logs]

    # 1. Requests Per Second
    rps = round(total / window_seconds, 2)

    # 2. IP Entropy
    ip_ent = calc_shannon_entropy(ips)

    # 3. URL Entropy
    url_ent = calc_shannon_entropy(urls)

    # 4. Inter-Arrival Time Coefficient of Variation
    intervals = [
        times[i] - times[i - 1]
        for i in range(1, len(times))
    ]

    if len(intervals) >= 2:

        mean_gap = sum(intervals) / len(intervals)
        std_gap = pstdev(intervals)

        iat_cv = (
            round(std_gap / mean_gap, 4)
            if mean_gap > 0 else 0.0
        )

    else:
        iat_cv = 0.0

    # 5. Maximum IP Share
    ip_counts = Counter(ips)
    top_ip_count = ip_counts.most_common(1)[0][1]

    max_ip_share = round(top_ip_count / total, 4)

    # 6. Error Rate (HTTP 4xx and 5xx)
    error_count = sum(1 for status in statuses if status >= 400)

    error_rate = round(error_count / total, 4)

    # Return all six traffic metrics
    return {
        "rps": rps,
        "ip_entropy": ip_ent,
        "url_entropy": url_ent,
        "iat_cv": iat_cv,
        "max_ip_share": max_ip_share,
        "error_rate": error_rate
    }
