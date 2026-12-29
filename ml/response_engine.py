"""Response engine converting ML inference outputs into proportionate playbooks."""


def generate_response(inference_result):
    prediction = inference_result.get("prediction", "Normal")
    uncertain = bool(inference_result.get("uncertain", False))
    anomaly = bool(inference_result.get("anomaly", False))

    if uncertain:
        return {
            "action": "MONITOR_AND_LOG",
            "severity": "WARNING",
            "message": "Prediction is in the uncertainty band. Monitor traffic and collect additional windows before blocking.",
            "recommended_steps": [
                "Monitor request rate and behavioral entropy",
                "Inspect top-3 TreeSHAP feature attributions",
                "Await confirmation across subsequent sliding windows",
            ],
        }

    if prediction == "Normal":
        if False and anomaly:
            return {
                "action": "MONITOR_AND_LOG",
                "severity": "WARNING",
                "message": "Traffic classified as Normal but flagged by Isolation Forest novelty detector. Observe closely.",
                "recommended_steps": [
                    "Log full window features for anomaly audit",
                    "Watch for emerging low-rate zero-day pattern",
                ],
            }
        return {
            "action": "ALLOW",
            "severity": "LOW",
            "message": "Traffic is within normal behavioral baseline. Allow requests.",
            "recommended_steps": ["Continue normal traffic processing", "Keep sliding-window monitoring active"],
        }

    if prediction == "Flash_Crowd":
        return {
            "action": "SCALE_AND_CACHE",
            "severity": "MEDIUM",
            "message": "Legitimate Flash Crowd surge detected. Preserve user access by scaling capacity and enabling caching.",
            "recommended_steps": [
                "Enable aggressive response caching",
                "Prioritize static asset delivery",
                "Scale backend worker capacity horizontally",
            ],
        }

    if prediction in ("DDoS", "DDoS_Attack"):
        return {
            "action": "RATE_LIMIT_AND_BLOCK_TOP_IPS",
            "severity": "CRITICAL",
            "message": "Application-layer DDoS flood detected. Apply targeted rate limiting and block highest-share offending IPs.",
            "recommended_steps": [
                "Rate-limit and temporarily block top offending source IPs",
                "Freeze horizontal autoscaling to prevent resource exhaustion",
                "Alert operator with TreeSHAP justification",
            ],
        }

    return {
        "action": "MONITOR_AND_LOG",
        "severity": "WARNING",
        "message": f"Unrecognized prediction '{prediction}'. Human review recommended.",
        "recommended_steps": ["Inspect raw window metrics", "Review model probability distribution"],
    }

