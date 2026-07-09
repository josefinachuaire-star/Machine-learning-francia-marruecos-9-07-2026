"""
Prediccion ML: Francia vs Marruecos
Mundial 2026 - Cuartos de Final (9 de julio de 2026)

Ejecutar: python predict.py
Dashboard: python dashboard.py
"""

from ml_pipeline import RESULTADO_LABELS, entrenar_y_predecir


def paso(num: int, titulo: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  PASO {num}: {titulo}")
    print(f"{'=' * 60}\n")


def main() -> None:
    paso(1, "Definir el problema")
    print(
        """
Objetivo: predecir el resultado de Francia vs Marruecos hoy.

Clases posibles:
  - victoria_local     -> gana Francia (juega de local en el estadio)
  - empate
  - victoria_visitante -> gana Marruecos

Contexto del partido (Mundial 2026, cuartos de final):
  - Francia: 5 victorias, 14 goles a favor, 2 en contra
  - Marruecos: elimino a Paises Bajos y Canada 3-0
  - Historial: Francia 5-2-1; semifinal 2022: Francia 2-0
  - Cuotas: Francia favorita (~63%), empate ~26%, Marruecos ~16%
"""
    )

    paso(2, "Entrenar modelos (Logistica, Random Forest, XGBoost)")
    resultado = entrenar_y_predecir()

    for r in resultado.resultados_modelos:
        print(f"--- {r.nombre} ---")
        print(f"  Precision test:  {r.accuracy:.1%}")
        print(f"  CV 5-fold:       {r.cv_mean:.1%} +/- {r.cv_std:.1%}")

    print(f"\n[OK] Mejor modelo: {resultado.mejor_modelo}")

    paso(3, "Importancia de variables (Random Forest)")
    print(resultado.importancias.to_string())

    paso(4, "Partido de hoy")
    p = resultado.partido.iloc[0]
    print(
        f"  Francia  - Ranking #{int(p['ranking_local'])}, "
        f"forma {int(p['forma_local_5'])} pts, {p['gol_avg_local']:.1f} goles/pj"
    )
    print(
        f"  Marruecos - Ranking #{int(p['ranking_visitante'])}, "
        f"forma {int(p['forma_visitante'])} pts, {p['gol_avg_visitante']:.1f} goles/pj"
    )

    paso(5, "PREDICCION FINAL")
    print("Probabilidades:\n")
    for clase, prob in sorted(resultado.probabilidades.items(), key=lambda x: -x[1]):
        barra = "#" * int(prob * 40)
        print(f"  {RESULTADO_LABELS[clase]:<22} {prob:>6.1%}  {barra}")

    print(f"\n>>> Prediccion: {RESULTADO_LABELS[resultado.prediccion]}")
    print(f">>> Modelo usado: {resultado.mejor_modelo}")
    print("\nPara ver el dashboard visual: python dashboard.py")


if __name__ == "__main__":
    main()
