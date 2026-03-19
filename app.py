"""
Web UI — Flask-based dashboard for the Semantic Cache Engine.

Run with:
    python app.py

Then open http://localhost:5000 in your browser.
"""

import os
import sys
import time

os.system("")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file

from cache_engine import SemanticCacheEngine
from domain_config import get_domain_config, get_all_domain_keys
from llm_providers import get_provider
from data_loader import load_dataset, build_query_response_pairs, list_available_datasets

app = Flask(__name__)

# ── Global engine state ──────────────────────────────────────────────
_engines: dict[str, SemanticCacheEngine] = {}
_current_domain: str = "clinical"
_provider = None


def _get_provider():
    global _provider
    if _provider is None:
        _provider = get_provider("auto", dataset_key="clinical")
    return _provider


def _get_engine(domain: str = None) -> SemanticCacheEngine:
    domain = domain or _current_domain
    if domain not in _engines:
        config = get_domain_config(domain)
        _engines[domain] = SemanticCacheEngine(config, llm_provider=_get_provider())
    return _engines[domain]


# ── Pages ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


# ── API Routes ────────────────────────────────────────────────────────

@app.route("/api/query", methods=["POST"])
def api_query():
    data = request.get_json()
    query_text = data.get("query", "").strip()
    if not query_text:
        return jsonify({"error": "Empty query"}), 400

    engine = _get_engine()
    result = engine.query(query_text)

    return jsonify({
        "response": result.response,
        "is_hit": result.is_hit,
        "was_safe": result.was_safe,
        "safety_reason": result.safety_reason,
        "similarity_score": round(result.similarity_score, 4),
        "latency_ms": round(result.latency_ms, 1),
        "matched_query": result.matched_query,
        "llm_provider_used": result.llm_provider_used,
        "pipeline_steps": result.pipeline_steps,
    })


@app.route("/api/stats")
def api_stats():
    engine = _get_engine()
    stats = engine.get_stats()
    stats["hit_rate"] = round(stats["hit_rate"], 1)
    stats["avg_latency_ms"] = round(stats["avg_latency_ms"], 1)
    stats["db_entries"] = engine.db.entry_count(engine.config.name)
    return jsonify(stats)


@app.route("/api/domain", methods=["POST"])
def api_switch_domain():
    global _current_domain
    data = request.get_json()
    new_domain = data.get("domain", "").strip().lower()

    if new_domain not in get_all_domain_keys():
        # Still allow it — will use default config
        pass

    _current_domain = new_domain
    engine = _get_engine(new_domain)

    # Auto-warm if empty
    warmed = 0
    if engine.cache_size == 0:
        try:
            df = load_dataset(new_domain, max_rows=200)
            pairs = build_query_response_pairs(df, new_domain)
            engine.bulk_insert(pairs, show_progress=False)
            warmed = engine.cache_size
        except Exception:
            pass

    return jsonify({
        "domain": new_domain,
        "domain_name": engine.config.name,
        "cache_size": engine.cache_size,
        "warmed": warmed,
        "threshold": engine.config.threshold,
    })


@app.route("/api/domains")
def api_domains():
    return jsonify({
        "domains": get_all_domain_keys(),
        "current": _current_domain,
    })


@app.route("/api/warm", methods=["POST"])
def api_warm():
    engine = _get_engine()
    try:
        df = load_dataset(_current_domain, max_rows=200)
        pairs = build_query_response_pairs(df, _current_domain)
        engine.clear()
        engine.bulk_insert(pairs, show_progress=False)
        return jsonify({"cache_size": engine.cache_size})
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/api/clear", methods=["POST"])
def api_clear():
    engine = _get_engine()
    engine.clear()
    return jsonify({"status": "cleared"})


@app.route("/api/logs")
def api_logs():
    log_path = Path(__file__).parent / "cache_operations.log"
    lines = []
    if log_path.exists():
        with open(log_path, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
        # Last 100 lines
        tail = all_lines[-100:]
        for line in tail:
            line = line.strip()
            if not line:
                continue
            event_type = "OTHER"
            if "| HIT" in line:
                event_type = "HIT"
            elif "| MISS" in line:
                event_type = "MISS"
            elif "| BLOCKED" in line:
                event_type = "BLOCKED"
            elif "| STORE" in line:
                event_type = "STORE"
            elif "| BULK" in line:
                event_type = "BULK"
            elif "| CLEAR" in line:
                event_type = "CLEAR"
            elif "| QUERY" in line:
                event_type = "QUERY"
            elif "| STATS" in line:
                event_type = "STATS"
            lines.append({"text": line, "type": event_type})
    return jsonify({"logs": lines})


@app.route("/api/export")
def api_export():
    engine = _get_engine()
    try:
        path = engine.logger.export_to_excel()
        return send_file(str(path), as_attachment=True,
                         download_name="cache_operations.xlsx")
    except ImportError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/db")
def api_db_info():
    engine = _get_engine()
    db = engine.db
    db_path = db.db_path
    db_size = os.path.getsize(db_path) if os.path.exists(db_path) else 0
    return jsonify({
        "path": db_path,
        "size_kb": round(db_size / 1024, 1),
        "total_entries": db.entry_count(),
        "domain_entries": db.entry_count(engine.config.name),
        "in_memory": engine.cache_size,
    })


# ── Init & Run ────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading embedding model...")
    engine = _get_engine("clinical")

    # Pre-warm if cache is empty
    if engine.cache_size == 0:
        try:
            df = load_dataset("clinical", max_rows=200)
            pairs = build_query_response_pairs(df, "clinical")
            engine.bulk_insert(pairs, show_progress=True)
            print(f"Cache pre-warmed with {engine.cache_size} entries")
        except FileNotFoundError:
            print("c.csv not found — cache starts empty")

    print(f"Provider: {_get_provider().name}")
    print(f"Starting web UI at http://localhost:5000")
    app.run(debug=False, port=5000)
