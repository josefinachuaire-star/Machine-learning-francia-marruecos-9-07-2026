"""Genera un dashboard HTML con graficos de la prediccion."""

from __future__ import annotations

import base64
import io
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from ml_pipeline import (
    CUOTAS_MERCADO,
    RESULTADO_LABELS,
    cargar_datos,
    crear_resultado,
    entrenar_y_predecir,
    ingenieria_features,
)

OUTPUT_PATH = Path(__file__).parent / "output" / "dashboard.html"

COLORES = {
    "victoria_local": "#0055A4",
    "empate": "#888888",
    "victoria_visitante": "#C1272D",
}


def fig_to_base64(fig: plt.Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight", facecolor="#0f1117")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def grafico_probabilidades(probas: dict[str, float], mercado: dict[str, float]) -> str:
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    clases = ["victoria_local", "empate", "victoria_visitante"]
    labels = [RESULTADO_LABELS[c] for c in clases]
    x = np.arange(len(clases))
    w = 0.35

    ml_vals = [probas.get(c, 0) * 100 for c in clases]
    mkt_vals = [mercado.get(c, 0) * 100 for c in clases]

    ax.bar(x - w / 2, ml_vals, w, label="Modelo ML", color=[COLORES[c] for c in clases], alpha=0.9)
    ax.bar(x + w / 2, mkt_vals, w, label="Cuotas mercado", color=[COLORES[c] for c in clases], alpha=0.4, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, color="white")
    ax.set_ylabel("Probabilidad (%)", color="white")
    ax.set_title("Francia vs Marruecos - Probabilidades", color="white", fontsize=13, pad=12)
    ax.tick_params(colors="white")
    ax.set_ylim(0, 100)
    ax.legend(facecolor="#1a1d27", edgecolor="#333", labelcolor="white")
    ax.spines[:].set_color("#333")
    ax.grid(axis="y", alpha=0.2)

    for i, (ml, mk) in enumerate(zip(ml_vals, mkt_vals)):
        ax.text(i - w / 2, ml + 1.5, f"{ml:.1f}%", ha="center", color="white", fontsize=9)
        ax.text(i + w / 2, mk + 1.5, f"{mk:.1f}%", ha="center", color="#aaa", fontsize=9)

    img = fig_to_base64(fig)
    plt.close(fig)
    return img


def grafico_comparacion_modelos(resultados) -> str:
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    nombres = [r.nombre for r in resultados]
    accs = [r.accuracy * 100 for r in resultados]
    cvs = [r.cv_mean * 100 for r in resultados]

    x = np.arange(len(nombres))
    ax.bar(x - 0.2, accs, 0.4, label="Test accuracy", color="#4CAF50", alpha=0.85)
    ax.bar(x + 0.2, cvs, 0.4, label="CV 5-fold", color="#FF9800", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(nombres, color="white", rotation=10)
    ax.set_ylabel("Precisión (%)", color="white")
    ax.set_title("Comparacion de modelos", color="white", fontsize=13)
    ax.tick_params(colors="white")
    ax.legend(facecolor="#1a1d27", edgecolor="#333", labelcolor="white")
    ax.spines[:].set_color("#333")
    ax.grid(axis="y", alpha=0.2)

    img = fig_to_base64(fig)
    plt.close(fig)
    return img


def grafico_importancias(importancias) -> str:
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    top = importancias.head(8)
    ax.barh(top.index[::-1], top.values[::-1], color="#2196F3", alpha=0.85)
    ax.set_xlabel("Importancia", color="white")
    ax.set_title("Top 8 variables (Random Forest)", color="white", fontsize=13)
    ax.tick_params(colors="white")
    ax.spines[:].set_color("#333")

    img = fig_to_base64(fig)
    plt.close(fig)
    return img


def grafico_historial_h2h() -> str:
    df = cargar_datos()
    h2h = df[
        ((df["local"] == "France") & (df["visitante"] == "Morocco"))
        | ((df["local"] == "Morocco") & (df["visitante"] == "France"))
    ].sort_values("fecha")

    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#1a1d27")

    resultados = []
    for _, row in h2h.iterrows():
        if row["goles_local"] > row["goles_visitante"]:
            ganador = row["local"]
        elif row["goles_local"] < row["goles_visitante"]:
            ganador = row["visitante"]
        else:
            ganador = "Empate"
        resultados.append(
            {
                "fecha": row["fecha"].strftime("%Y"),
                "marcador": f"{int(row['goles_local'])}-{int(row['goles_visitante'])}",
                "ganador": ganador,
            }
        )

    colores_bar = [
        COLORES["victoria_local"] if r["ganador"] == "France"
        else COLORES["victoria_visitante"] if r["ganador"] == "Morocco"
        else COLORES["empate"]
        for r in resultados
    ]

    ax.bar(range(len(resultados)), [1] * len(resultados), color=colores_bar, alpha=0.85)
    for i, r in enumerate(resultados):
        ax.text(i, 0.5, f"{r['fecha']}\n{r['marcador']}", ha="center", va="center",
                color="white", fontsize=9, fontweight="bold")

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Historial Francia vs Marruecos", color="white", fontsize=13)
    ax.spines[:].set_visible(False)

    img = fig_to_base64(fig)
    plt.close(fig)
    return img


def generar_dashboard() -> Path:
    sns.set_theme(style="darkgrid", rc={"axes.facecolor": "#1a1d27"})
    resultado = entrenar_y_predecir()

    img_probas = grafico_probabilidades(resultado.probabilidades, CUOTAS_MERCADO)
    img_modelos = grafico_comparacion_modelos(resultado.resultados_modelos)
    img_import = grafico_importancias(resultado.importancias)
    img_h2h = grafico_historial_h2h()

    pred_label = RESULTADO_LABELS[resultado.prediccion]
    prob_ganador = max(resultado.probabilidades.values())

    filas_modelos = ""
    for r in resultado.resultados_modelos:
        sel = " class='best'" if r.nombre == resultado.mejor_modelo else ""
        filas_modelos += (
            f"<tr{sel}><td>{r.nombre}</td>"
            f"<td>{r.accuracy:.1%}</td>"
            f"<td>{r.cv_mean:.1%} +/- {r.cv_std:.1%}</td></tr>"
        )

    partido = resultado.partido.iloc[0]
    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Francia vs Marruecos - Dashboard ML</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e8e8e8; }}
    .header {{ background: linear-gradient(135deg, #0055A4 0%, #1a1d27 50%, #C1272D 100%);
               padding: 2rem; text-align: center; }}
    .header h1 {{ font-size: 2rem; margin-bottom: 0.3rem; }}
    .header p {{ color: #ccc; font-size: 0.95rem; }}
    .prediction-box {{ background: #1a1d27; border: 2px solid #4CAF50; border-radius: 12px;
                       margin: 1.5rem auto; max-width: 600px; padding: 1.5rem; text-align: center; }}
    .prediction-box .winner {{ font-size: 1.8rem; font-weight: bold; color: #4CAF50; }}
    .prediction-box .prob {{ font-size: 1.1rem; color: #aaa; margin-top: 0.5rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
             gap: 1.5rem; padding: 1.5rem; max-width: 1200px; margin: 0 auto; }}
    .card {{ background: #1a1d27; border-radius: 12px; padding: 1.2rem; border: 1px solid #2a2d37; }}
    .card h2 {{ font-size: 1rem; color: #aaa; margin-bottom: 1rem; text-transform: uppercase;
                letter-spacing: 0.05em; }}
    .card img {{ width: 100%; border-radius: 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    th, td {{ padding: 0.6rem 0.8rem; text-align: left; border-bottom: 1px solid #2a2d37; }}
    th {{ color: #888; font-weight: 500; }}
    tr.best {{ background: #1e3a1e; }}
    tr.best td:first-child::after {{ content: ' *'; color: #4CAF50; }}
    .stats {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; }}
    .stat {{ background: #0f1117; border-radius: 8px; padding: 0.8rem; text-align: center; }}
    .stat .val {{ font-size: 1.4rem; font-weight: bold; color: #4CAF50; }}
    .stat .lbl {{ font-size: 0.75rem; color: #888; margin-top: 0.2rem; }}
    .footer {{ text-align: center; padding: 1.5rem; color: #555; font-size: 0.8rem; }}
  </style>
</head>
<body>
  <div class="header">
    <h1>Francia vs Marruecos</h1>
    <p>Mundial 2026 - Cuartos de Final | Gillette Stadium | 9 de julio de 2026</p>
  </div>

  <div class="prediction-box">
    <div class="winner">Prediccion: {pred_label}</div>
    <div class="prob">Confianza: {prob_ganador:.1%} | Modelo: {resultado.mejor_modelo}</div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Probabilidades ML vs Mercado</h2>
      <img src="data:image/png;base64,{img_probas}" alt="Probabilidades">
    </div>
    <div class="card">
      <h2>Comparacion de modelos</h2>
      <img src="data:image/png;base64,{img_modelos}" alt="Modelos">
    </div>
    <div class="card">
      <h2>Estadisticas del partido</h2>
      <div class="stats">
        <div class="stat"><div class="val">#{int(partido['ranking_local'])}</div><div class="lbl">Ranking Francia</div></div>
        <div class="stat"><div class="val">#{int(partido['ranking_visitante'])}</div><div class="lbl">Ranking Marruecos</div></div>
        <div class="stat"><div class="val">{int(partido['forma_local_5'])} pts</div><div class="lbl">Forma Francia (5PJ)</div></div>
        <div class="stat"><div class="val">{int(partido['forma_visitante'])} pts</div><div class="lbl">Forma Marruecos (5PJ)</div></div>
        <div class="stat"><div class="val">{partido['gol_avg_local']:.1f}</div><div class="lbl">Goles/partido Francia</div></div>
        <div class="stat"><div class="val">{partido['gol_avg_visitante']:.1f}</div><div class="lbl">Goles/partido Marruecos</div></div>
      </div>
    </div>
    <div class="card">
      <h2>Rendimiento de modelos</h2>
      <table>
        <thead><tr><th>Modelo</th><th>Test</th><th>CV 5-fold</th></tr></thead>
        <tbody>{filas_modelos}</tbody>
      </table>
    </div>
    <div class="card">
      <h2>Importancia de variables</h2>
      <img src="data:image/png;base64,{img_import}" alt="Importancias">
    </div>
    <div class="card">
      <h2>Historial H2H</h2>
      <img src="data:image/png;base64,{img_h2h}" alt="Historial">
    </div>
  </div>

  <div class="footer">
    Generado el {datetime.now().strftime("%d/%m/%Y %H:%M")} | Proyecto france-marruecos-ml
  </div>
</body>
</html>"""

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    return OUTPUT_PATH


if __name__ == "__main__":
    path = generar_dashboard()
    print(f"Dashboard generado: {path}")
