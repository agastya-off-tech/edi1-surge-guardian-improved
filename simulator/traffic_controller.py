"""Bounded, localhost-only traffic simulator calibrated to real surge RPS windows."""
import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from requests.adapters import HTTPAdapter

BASE_URL = "http://127.0.0.1:8000"
URLS = ["/home", "/products", "/search", "/cart", "/checkout", "/login"]
TIMEOUT = 4


def _make_session(pool_size):
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("http://", adapter)
    return session


def send_one(session, ip, path, start_at):
    delay = start_at - time.monotonic()
    if delay > 0:
        time.sleep(delay)
    try:
        response = session.get(
            BASE_URL + path,
            headers={"X-Forwarded-For": ip},
            timeout=TIMEOUT,
        )
        return response.status_code
    except requests.RequestException as exc:
        return f"ERROR: {exc}"


def run_jobs(jobs, workers):
    start = time.monotonic()
    results = []
    session = _make_session(workers + 8)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(send_one, session, ip, path, start + offset)
                for offset, ip, path in jobs
            ]
            for future in as_completed(futures):
                results.append(future.result())
    finally:
        session.close()
    return results


def run_normal():
    jobs = []
    for i in range(125):
        offset = random.uniform(0.0, 4.8)
        ip = f"192.0.2.{(i % 40) + 1}"
        jobs.append((max(0.0, offset), ip, random.choice(URLS)))
    return run_jobs(jobs, workers=16)


def run_flash_crowd():
    jobs = []
    for i in range(800):
        offset = random.uniform(0.0, 4.8)
        ip = f"198.18.{(i // 250) + 1}.{(i % 250) + 1}"
        jobs.append((offset, ip, random.choice(URLS)))
    return run_jobs(jobs, workers=48)


def run_ddos():
    jobs = []
    for i in range(900):
        offset = i * (4.8 / 900.0)
        ip = f"198.51.100.{(i % 8) + 1}"
        path = "/login" if random.random() < 0.95 else random.choice(URLS)
        jobs.append((offset, ip, path))
    return run_jobs(jobs, workers=48)


def check_backend():
    try:
        response = requests.get(BASE_URL + "/health", timeout=TIMEOUT)
        response.raise_for_status()
        return True
    except requests.RequestException:
        return False


def main():
    parser = argparse.ArgumentParser(description="Run bounded localhost traffic scenarios.")
    parser.add_argument("scenario", choices=["normal", "flash", "ddos", "all"], nargs="?", default="all")
    args = parser.parse_args()

    if not check_backend():
        print("Backend is not reachable. Start it first with:")
        print("uv run uvicorn backend.server:app --host 127.0.0.1 --port 8000")
        return

    scenarios = {
        "normal": ("NORMAL (~25 RPS)", run_normal),
        "flash": ("FLASH CROWD (~160 RPS)", run_flash_crowd),
        "ddos": ("L7 DDOS ATTACK (~180 RPS)", run_ddos),
    }
    selected = list(scenarios) if args.scenario == "all" else [args.scenario]

    for idx, key in enumerate(selected):
        if idx > 0:
            print("\nWaiting 6 seconds for previous 5-second sliding window to clear...")
            time.sleep(6)
        label, function = scenarios[key]
        print(f"\nRunning {label} against {BASE_URL} ...")
        results = function()
        success = sum(1 for item in results if isinstance(item, int) and item < 400)
        failures = len(results) - success
        print(f"Requests attempted: {len(results)} | Successful: {success} | Errors: {failures}")
        try:
            m = requests.get(BASE_URL + "/metrics/latest", timeout=TIMEOUT).json()
            print(
                f"Window RPS: {m.get('rps')} | IP Ent: {m.get('ip_entropy')} | "
                f"URL Ent: {m.get('url_entropy')} | Max IP Share: {m.get('max_ip_share')}"
            )
            print(
                f"ML Prediction: {m.get('prediction')} (Flash={m.get('flash_prob')}, "
                f"DDoS={m.get('ddos_prob')}) -> Action: {m.get('recommended_action')}"
            )
            print(f"Static 120 RPS Baseline: {m.get('fixed_threshold')}")
            if m.get("top_reasons"):
                print("Top TreeSHAP Reasons:", m["top_reasons"])
        except requests.RequestException as exc:
            print("Could not read metrics:", exc)


if __name__ == "__main__":
    main()

