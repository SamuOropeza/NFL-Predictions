"""Genera el dashboard local: dashboard/index.html (ábrelo con doble clic; no se sube a GitHub).

    python scripts/generar_dashboard.py
"""
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nflpred import dashboard  # noqa: E402

if __name__ == "__main__":
    f = dashboard.generar()
    print(f"Dashboard: {f}")
    if "--abrir" in sys.argv:
        webbrowser.open(f.as_uri())
