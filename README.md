# EDI-1: Intelligent Traffic Surge Detection (Flash Crowds vs. DDoS)

## Quick Run (3 Terminals)
1. Backend (Advik): `uvicorn backend.server:app --port 8000`
2. Frontend (Adityaraj): `streamlit run dashboard/app.py`
3. Simulator (Afan): `python simulator/run_traffic.py --mode flash` or `--mode ddos`
