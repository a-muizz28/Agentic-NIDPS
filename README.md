![](docs/figures/wordmark.png)

# Agentic Firewall IDS

Hybrid intrusion-detection platform with a **Fast Path** for sub-ms packet decisions and an **LLM Control Plane** that tunes policies, validates safety, and generates reports.

---
## TL;DR
- Fast Path: Python + XGBoost/Autoencoder; ingests packets, decides ALLOW / RATE_LIMIT / BLOCK; writes alerts to `data/alerts` and logs to `logs/fast_path`.
- Control Plane: LangGraph workflow + Ollama; reads alerts, uses RAG on ChromaDB, proposes/validates policy changes, emits reports to `logs/control_plane`.
- Config lives in `configs/fast_path_config.yaml` and `configs/control_plane_config.yaml` (both comment-free for publishing).

---
## Repository Map
- `src/fast_path/` – data-plane pipeline (`packet_capture`, `flow_manager`, `feature_extractor`, `ml_engine`, `decision_engine`, `action_handler`, `alert_generator`, `logger`).
- `src/control_plane/` – agent pipeline (`agent.py`, `agent_workflow.py`, `knowledge_base.py`, `llm_engine.py`, `report_generator.py`, `prompts.py`, `config_manager.py`).
- `configs/` – runtime YAML.
- `models/` – XGBoost model, autoencoder weights, scalers (replace with your artifacts if publishing).
- `data/` – alerts and ChromaDB persistence (keep private).
- `scripts/` – run helpers.
- `docker-compose.yml`, `Dockerfile.fastpath`, `Dockerfile.controlplane` – container stack.

---
## Quick Start (Docker)
```bash
git clone <your-repo-url> agentic-firewall-ids
cd agentic-firewall-ids
notepad configs/fast_path_config.yaml
notepad configs/control_plane_config.yaml

docker compose build
docker compose up -d
docker exec agentic-firewall-ollama ollama pull llama3.2
```
Common ops:
```bash
docker compose logs -f fast-path
docker compose logs -f control-plane
docker stats
docker compose down
docker system prune -a   # careful
```

---
## Quick Start (Local dev)
```bash
pip install -r requirements.txt
ollama pull llama3.2

python scripts/run_fast_path.py --interface eth0 --mode live
python scripts/run_fast_path.py --mode replay --pcap-file data/raw/sample.pcap

python scripts/run_control_plane.py --mode single
python scripts/run_control_plane.py --mode continuous --interval 480
```

---
## Configuration Cheatsheet
### Fast Path (`configs/fast_path_config.yaml`)
- `policy.mode` – `permissive|balanced|strict|monitor_only`
- `policy.thresholds` – XGBoost/AE cutoffs; per-port overrides in `port_specific_thresholds`.
- `actions.blocking_enabled` – enable iptables/nftables enforcement.
- `actions.rate_limit` – token bucket defaults and `port_limits`.
- `network.interface` – capture NIC; `mode: live|replay`; `pcap_file` for replay.
- `logging.*` – per-stream paths/rotation; `enable_rich_display` for console formatting.

### Control Plane (`configs/control_plane_config.yaml`)
- `analysis.interval_seconds` – cadence (default 480s).
- `llm` – Ollama model, base_url, temperature, max_tokens.
- `rag` – ChromaDB path, similarity_threshold, cache settings.
- `safety` – max_threshold_change, validation attempts, dry_run_mode.
- `reporting` – formats (`json|markdown|html`), output_dir, include_visualizations.
- `paths` – alerts dir, decision log, policies dir.

---
## Deployment Scripts & Memory Fixes (from DEPLOYMENT_GUIDE)
- Resource caps baked into `docker-compose.yml` (example: Ollama 2 CPU / 4GB, Fast Path 2 CPU / 2GB, Control Plane 1.5 CPU / 1.5GB).
- Bounded buffers & rolling windows added in fast-path modules to stop memory growth (`flow_manager.py`, `ml_engine.py`, `feature_extractor.py`, `decision_engine.py`, `action_handler.py`, `alert_generator.py`).
- Scripts: `deploy_with_fixes.sh` / `deploy_with_fixes.ps1` for one-shot deploy; `monitor_memory.py` for live container memory watch.
- Quick deploy: `./deploy_with_fixes.sh` (Linux/Mac) or `./deploy_with_fixes.ps1` (Windows).
- Monitor: `python monitor_memory.py` or `docker stats`.

---
## Architecture (text sketch)
```
Packets -> capture -> flow_manager -> feature_extractor -> ml_engine -> decision_engine -> actions
                                  |
                                  +--> alerts (JSONL) + fast_path logs

Control Plane consumes alerts -> RAG (ChromaDB) + LLM (Ollama) -> validation -> decision ->
execution (policy changes, knowledge base) -> reports/logs
```

---
## Observability
- Fast Path logs: `logs/fast_path/` (decisions, performance, errors).
- Control Plane logs: `logs/control_plane/llm_decisions.log`, `logs/control_plane/control_plane.log`.
- Alerts: `data/alerts/alerts_*.jsonl`.
- Reports: `logs/control_plane/reports/` (json/markdown/html).
- Knowledge Base: `data/control_plane/chroma_db` (persisted ChromaDB).

---
## Troubleshooting
- Fast Path not capturing: verify NIC name and host networking (`docker exec agentic-firewall-fastpath ip link show`).
- LLM unreachable: check `ollama` service and `llm.base_url` in control-plane config.
- Empty alerts: ensure `alert_generator` enabled and `data/alerts` writeable.
- ChromaDB corruption: remove `data/control_plane/chroma_db` to rebuild (loses history).

---
## Cleaning for Public Release
- Delete or gitignore: `data/`, `logs/`, `models/` (if proprietary), `venv/`, any `.pcap` or `.log` files.
- Scrub configs for secrets/IPs before publishing.

---
## License
Add a `LICENSE` file before publishing.

---
## Maintainers
- Control Plane / LLM: `src/control_plane/*`
- Fast Path / ML: `src/fast_path/*`
- Packaging / Ops: Dockerfiles, compose, `scripts/`
