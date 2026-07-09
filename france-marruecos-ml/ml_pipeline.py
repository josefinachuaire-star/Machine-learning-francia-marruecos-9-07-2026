"""Pipeline ML compartido para prediccion de partidos internacionales."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

DATA_PATH = Path(__file__).parent / "data" / "partidos_internacionales.csv"

KNOCKOUT_PHASES = {"Round of 16", "Quarterfinal", "Semifinal", "Final", "Third Place"}

FEATURES = [
    "ranking_local",
    "ranking_visitante",
    "forma_local_5",
    "forma_visitante",
    "gol_avg_local",
    "gol_avg_visitante",
    "goles_contra_local",
    "goles_contra_visitante",
    "diferencia_ranking",
    "diferencia_forma",
    "diferencia_goles",
    "diferencia_defensa",
    "es_eliminatoria",
    "es_mundial",
]

TARGET = "resultado"

RESULTADO_LABELS = {
    "victoria_local": "Victoria Francia",
    "empate": "Empate",
    "victoria_visitante": "Victoria Marruecos",
}

# Cuotas de mercado aproximadas (FOX Sports, jul 2026)
CUOTAS_MERCADO = {
    "victoria_local": 0.637,
    "empate": 0.259,
    "victoria_visitante": 0.164,
}


def crear_resultado(goles_local: int, goles_visitante: int) -> str:
    if goles_local > goles_visitante:
        return "victoria_local"
    if goles_local < goles_visitante:
        return "victoria_visitante"
    return "empate"


def ingenieria_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["resultado"] = out.apply(
        lambda r: crear_resultado(r["goles_local"], r["goles_visitante"]), axis=1
    )
    out["diferencia_ranking"] = out["ranking_visitante"] - out["ranking_local"]
    out["diferencia_forma"] = out["forma_local_5"] - out["forma_visitante"]
    out["diferencia_goles"] = out["gol_avg_local"] - out["gol_avg_visitante"]
    out["diferencia_defensa"] = out["goles_contra_visitante"] - out["goles_contra_local"]
    out["es_eliminatoria"] = out["fase"].isin(KNOCKOUT_PHASES).astype(int)
    out["es_mundial"] = (out["torneo"] == "World Cup").astype(int)
    return out


def cargar_datos() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, parse_dates=["fecha"])


def partido_francia_marruecos() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "fecha": "2026-07-09",
                "local": "France",
                "visitante": "Morocco",
                "goles_local": np.nan,
                "goles_visitante": np.nan,
                "torneo": "World Cup",
                "fase": "Quarterfinal",
                "ranking_local": 2,
                "ranking_visitante": 13,
                "forma_local_5": 15,
                "forma_visitante": 12,
                "gol_avg_local": 2.8,
                "gol_avg_visitante": 1.6,
                "goles_contra_local": 0.4,
                "goles_contra_visitante": 0.6,
            }
        ]
    )


@dataclass
class ResultadoModelo:
    nombre: str
    accuracy: float
    cv_mean: float
    cv_std: float
    modelo: object
    usa_scaler: bool


@dataclass
class PrediccionPartido:
    probabilidades: dict[str, float]
    prediccion: str
    mejor_modelo: str
    resultados_modelos: list[ResultadoModelo]
    importancias: pd.Series
    scaler: StandardScaler
    partido: pd.DataFrame


def _label_to_idx(y: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    clases = sorted(y.unique())
    mapping = {c: i for i, c in enumerate(clases)}
    return y.map(mapping), mapping


def entrenar_y_predecir() -> PrediccionPartido:
    df = ingenieria_features(cargar_datos())
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    y_train_idx, class_map = _label_to_idx(y_train)
    y_test_idx = y_test.map(class_map)

    modelos_config = {
        "Regresion Logistica": (
            LogisticRegression(max_iter=1000, random_state=42),
            True,
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=42),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.1,
                random_state=42,
                eval_metric="mlogloss",
            ),
            False,
        ),
    }

    resultados: list[ResultadoModelo] = []
    mejor: ResultadoModelo | None = None

    for nombre, (modelo, usa_scaler) in modelos_config.items():
        if nombre == "XGBoost":
            modelo.fit(X_train, y_train_idx)
            y_pred_idx = modelo.predict(X_test)
            y_pred = pd.Series(y_pred_idx).map({v: k for k, v in class_map.items()})
            cv = cross_val_score(modelo, X_train, y_train_idx, cv=5)
        elif usa_scaler:
            modelo.fit(X_train_scaled, y_train)
            y_pred = modelo.predict(X_test_scaled)
            cv = cross_val_score(modelo, X_train_scaled, y_train, cv=5)
        else:
            modelo.fit(X_train, y_train)
            y_pred = modelo.predict(X_test)
            cv = cross_val_score(modelo, X_train, y_train, cv=5)

        acc = accuracy_score(y_test, y_pred)
        resultado = ResultadoModelo(
            nombre=nombre,
            accuracy=acc,
            cv_mean=cv.mean(),
            cv_std=cv.std(),
            modelo=modelo,
            usa_scaler=usa_scaler,
        )
        resultados.append(resultado)

        if mejor is None or acc > mejor.accuracy or (
            acc == mejor.accuracy and cv.mean() > mejor.cv_mean
        ):
            mejor = resultado

    assert mejor is not None

    partido = ingenieria_features(partido_francia_marruecos())
    X_hoy = partido[FEATURES]

    if mejor.nombre == "XGBoost":
        probas_raw = mejor.modelo.predict_proba(X_hoy)[0]
        inv_map = {v: k for k, v in class_map.items()}
        clases = [inv_map[i] for i in range(len(probas_raw))]
        probas = dict(zip(clases, probas_raw))
        pred_idx = int(mejor.modelo.predict(X_hoy)[0])
        prediccion = inv_map[pred_idx]
    elif mejor.usa_scaler:
        X_hoy_scaled = scaler.transform(X_hoy)
        probas_raw = mejor.modelo.predict_proba(X_hoy_scaled)[0]
        clases = list(mejor.modelo.classes_)
        probas = dict(zip(clases, probas_raw))
        prediccion = mejor.modelo.predict(X_hoy_scaled)[0]
    else:
        probas_raw = mejor.modelo.predict_proba(X_hoy)[0]
        clases = list(mejor.modelo.classes_)
        probas = dict(zip(clases, probas_raw))
        prediccion = mejor.modelo.predict(X_hoy)[0]

    rf = next(r.modelo for r in resultados if r.nombre == "Random Forest")
    importancias = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(
        ascending=False
    )

    return PrediccionPartido(
        probabilidades=probas,
        prediccion=prediccion,
        mejor_modelo=mejor.nombre,
        resultados_modelos=resultados,
        importancias=importancias,
        scaler=scaler,
        partido=partido,
    )
