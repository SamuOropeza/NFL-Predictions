"""Genera el dashboard local: dashboard/index.html (ábrelo con doble clic; no se sube a GitHub).

    git pull                                              # trae lo que subió el bot
    python scripts/generar_dashboard.py --actualizar --abrir

--actualizar  baja los resultados más recientes de 2026 antes de generar (recomendado)
--abrir       lo abre en el navegador al terminar
"""
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nflpred import dashboard, panel  # noqa: E402

if __name__ == "__main__":
    if "--actualizar" in sys.argv:
        panel.actualizar_datos()
    f = dashboard.generar()
    print(f"Dashboard: {f}")
    print(f"Semana a jugar: {panel.semana_actual()}  (debe coincidir con el encabezado del dashboard)")
    if "--abrir" in sys.argv:
        webbrowser.open(f.as_uri())
