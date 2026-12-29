def evaluate_fixed_threshold(rps, threshold=200.0):
    alert = float(rps) > float(threshold)
    dropped_pct = round(((rps - threshold) / rps) * 100, 1) if alert and rps > 0 else 0.0
    return {
        "threshold": threshold,
        "alert": alert,
        "decision": "BLOCK_EXCESS" if alert else "ALLOW",
        "est_dropped_pct": dropped_pct,
    }
