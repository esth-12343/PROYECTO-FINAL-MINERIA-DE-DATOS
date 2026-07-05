"""
Sentiment140 Dashboard — Backend local
Corre con: python app.py
Abre:       http://localhost:5000
"""
import os, json, sys
from pathlib import Path
from flask import Flask, jsonify, send_from_directory, request
from flask_cors import CORS

BASE    = Path(__file__).parent
FIGS    = BASE.parent / "figs"
RESULT  = BASE / "results.json"
FRONT   = BASE.parent / "frontend"

FIGS.mkdir(exist_ok=True)
sys.path.insert(0, str(BASE))

app = Flask(__name__, static_folder=str(FRONT))
CORS(app)

# ── helpers ──────────────────────────────────────────────────────────────
def load_results():
    if RESULT.exists():
        return json.loads(RESULT.read_text(encoding="utf-8"))
    return {"error": "results.json no encontrado. Corre el pipeline primero."}

# ── sirve el frontend ─────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(str(FRONT), "index.html")

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(str(FRONT), path)

# ── API ───────────────────────────────────────────────────────────────────
@app.route("/api/status")
def status():
    csv_path = BASE.parent / "data" / "training.1600000.processed.noemoticon.csv"
    return jsonify({
        "csv_listo": csv_path.exists(),
        "results_listo": RESULT.exists(),
        "figuras": len(list(FIGS.glob("*.png"))),
        "csv_esperado": str(csv_path)
    })

@app.route("/api/results")
def api_results():
    return jsonify(load_results())

@app.route("/api/figs/<filename>")
def api_fig(filename):
    if not filename.endswith(".png"):
        return "Solo PNG", 400
    return send_from_directory(str(FIGS), filename)

@app.route("/api/run", methods=["POST"])
def api_run():
    """Corre el pipeline completo con el CSV real."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        os.chdir(BASE)
        from pipeline_sentiment140 import main
        results = main()
        # copiar figs al lugar correcto
        import shutil
        for f in (BASE / "figs").glob("*.png"):
            shutil.copy(f, FIGS / f.name)
        RESULT.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        return jsonify({"ok": True, "results": results})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

if __name__ == "__main__":
    print("\n══════════════════════════════════════")
    print("  Sentiment140 Dashboard")
    print("  → http://localhost:5000")
    print("══════════════════════════════════════\n")
    app.run(debug=True, port=5000)
