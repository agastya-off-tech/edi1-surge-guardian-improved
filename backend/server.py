"""FastAPI sliding-window telemetry backend integrated with ML, Response Engine, and Baseline Benchmark."""
import csv
import os
import time
from collections import deque
from datetime import datetime
from threading import Lock

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.window_aggregator import compute_window_features

try:
    from baseline.fixed_threshold import evaluate_fixed_threshold
except Exception:
    def evaluate_fixed_threshold(rps, threshold=120.0):
        alert = rps >= threshold
        return {
            "threshold_rps": threshold,
            "alert": alert,
            "prediction": "DDoS_Attack" if alert else "Normal",
            "decision": "BLOCK_EXCESS" if alert else "ALLOW",
        }

try:
    from ml.inference import predict_window
    ML_MODE = "real_model_bundle"
except Exception as exc:
    ML_MODE = f"fallback ({exc})"

    def predict_window(features):
        rps = features["rps"]
        if rps < 80:
            return {"prediction": "Normal", "prediction_source": "Fallback", "probabilities": {"Normal": 0.93, "Flash_Crowd": 0.05, "DDoS_Attack": 0.02}, "uncertain": False, "anomaly": False, "anomaly_score": 0.0, "top_reasons": []}
        if features["url_entropy"] > 1.0 and features["ip_entropy"] > 4.0:
            return {"prediction": "Flash_Crowd", "prediction_source": "Fallback", "probabilities": {"Normal": 0.02, "Flash_Crowd": 0.88, "DDoS_Attack": 0.10}, "uncertain": False, "anomaly": False, "anomaly_score": 0.0, "top_reasons": []}
        return {"prediction": "DDoS_Attack", "prediction_source": "Fallback", "probabilities": {"Normal": 0.01, "Flash_Crowd": 0.09, "DDoS_Attack": 0.90}, "uncertain": False, "anomaly": True, "anomaly_score": -0.1, "top_reasons": []}

from ml.response_engine import generate_response

app = FastAPI(
    title="EDI-1 Intelligent Traffic Surge Detection Backend",
    description="Real-time sliding-window behavioral telemetry, Two-Stage Hybrid ML + TreeSHAP, Adaptive Playbooks, and Fixed-Threshold Benchmark.",
    version="2.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

WINDOW_SECONDS = 5.0
MAX_EVENTS = 25000
CSV_FLUSH_BATCH = 50

live_logs = deque(maxlen=MAX_EVENTS)
metric_history = deque(maxlen=100)
csv_buffer = []
events_lock = Lock()

live_comparison = {
    "windows_evaluated": 0,
    "ml_flash_crowds_preserved": 0,
    "static_flash_crowds_false_blocked": 0,
    "ml_ddos_detected": 0,
    "static_ddos_detected": 0,
    "ml_uncertain_windows": 0,
}

LOG_CSV = os.path.join("data", "traffic_log.csv")
os.makedirs("data", exist_ok=True)
if not os.path.exists(LOG_CSV) or os.path.getsize(LOG_CSV) == 0:
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["timestamp", "ip", "url", "status"])

MONITORED_PATHS = {"/home", "/products", "/search", "/cart", "/checkout", "/login"}


def _flush_csv_locked():
    if not csv_buffer:
        return
    try:
        with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(csv_buffer)
        csv_buffer.clear()
    except OSError:
        pass


@app.middleware("http")
async def log_requests(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path in MONITORED_PATHS:
        now = time.monotonic()
        client_ip = request.headers.get(
            "X-Forwarded-For",
            request.client.host if request.client else "unknown",
        ).split(",")[0].strip()
        entry = {
            "timestamp": now,
            "wall_time": datetime.now().strftime("%H:%M:%S"),
            "ip": client_ip,
            "url": path,
            "status": response.status_code,
        }
        with events_lock:
            live_logs.append(entry)
            csv_buffer.append([entry["wall_time"], client_ip, path, response.status_code])
            if len(csv_buffer) >= CSV_FLUSH_BATCH:
                _flush_csv_locked()
    return response


@app.get("/home")
def home():
    return {"page": "home"}

@app.get("/products")
def products():
    return {"page": "products"}

@app.get("/search")
def search():
    return {"page": "search"}

@app.get("/cart")
def cart():
    return {"page": "cart"}

@app.get("/checkout")
def checkout():
    return {"page": "checkout"}

@app.get("/login")
def login():
    return {"page": "login"}

@app.get("/health")
async def health():
    return {"status": "running", "ml_mode": ML_MODE, "window_seconds": WINDOW_SECONDS, "message": "EDI-1 Surge Detection backend is ready"}

@app.get("/metrics/latest")
async def get_latest_metrics():
    cutoff = time.monotonic() - WINDOW_SECONDS
    with events_lock:
        _flush_csv_locked()
        recent = [row.copy() for row in live_logs if row["timestamp"] >= cutoff]
        total_logged = len(live_logs)

    features = compute_window_features(recent, WINDOW_SECONDS)
    ml_out = predict_window(features)
    response_out = generate_response(ml_out)
    baseline_out = evaluate_fixed_threshold(features["rps"], 120.0)

    probs = ml_out.get("probabilities", {})
    pred = ml_out.get("prediction", "Normal")
    snapshot = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "window_seconds": WINDOW_SECONDS,
        "request_count": len(recent),
        "total_requests_logged": total_logged,
        **features,
        "prediction": pred,
        "prediction_source": ml_out.get("prediction_source", "Stage 2 machine learning"),
        "normal_prob": probs.get("Normal", 0.0),
        "flash_prob": probs.get("Flash_Crowd", ml_out.get("flash_prob", 0.0)),
        "ddos_prob": probs.get("DDoS_Attack", probs.get("DDoS", ml_out.get("ddos_prob", 0.0))),
        "probabilities": probs,
        "uncertain": ml_out.get("uncertain", False),
        "anomaly": ml_out.get("anomaly", False),
        "anomaly_score": ml_out.get("anomaly_score", 0.0),
        "top_reasons": ml_out.get("top_reasons", []),
        "recommended_action": response_out.get("action", "ALLOW"),
        "severity": response_out.get("severity", "LOW"),
        "response_message": response_out.get("message", ""),
        "recommended_steps": response_out.get("recommended_steps", []),
        "fixed_threshold": baseline_out,
    }

    with events_lock:
        metric_history.append(snapshot.copy())
        if len(recent) > 0:
            live_comparison["windows_evaluated"] += 1
            if ml_out.get("uncertain", False):
                live_comparison["ml_uncertain_windows"] += 1
            if pred == "Flash_Crowd":
                live_comparison["ml_flash_crowds_preserved"] += 1
                if baseline_out.get("alert"):
                    live_comparison["static_flash_crowds_false_blocked"] += 1
            elif pred in ("DDoS", "DDoS_Attack"):
                live_comparison["ml_ddos_detected"] += 1
                if baseline_out.get("alert"):
                    live_comparison["static_ddos_detected"] += 1
    return snapshot

@app.get("/metrics/benchmark")
async def get_benchmark_summary():
    offline_summary = []
    summary_csv = os.path.join("data", "model_comparison_summary.csv")
    if os.path.exists(summary_csv):
        with open(summary_csv, "r", encoding="utf-8") as f:
            offline_summary = list(csv.DictReader(f))
    with events_lock:
        live_copy = dict(live_comparison)
    return {"ml_mode": ML_MODE, "live_comparison": live_copy, "offline_benchmark_summary": offline_summary}

@app.get("/metrics/history")
async def get_metric_history():
    with events_lock:
        return list(metric_history)

@app.get("/logs/recent")
async def get_recent_logs():
    with events_lock:
        return list(live_logs)[-15:][::-1]



from fastapi.responses import FileResponse, RedirectResponse

@app.get("/", include_in_schema=False)
async def root_redirect():
    return RedirectResponse(url="/ui")

@app.get("/ui", include_in_schema=False)
async def live_ui():
    return FileResponse(os.path.join("frontend", "live_monitor.html"))
