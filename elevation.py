"""
Análise de elevação e inclinação dos trechos de corrida.

Extrai dados de elevação do GPX, consulta API Open-Elevation como
fallback, calcula inclinação percentual e classifica segmentos do percurso.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import requests


def get_elevation_from_gpx(df: pd.DataFrame) -> pd.DataFrame:
    """
    Retorna os dados de elevação já presentes no GPX.

    Se a coluna 'ele' existir e tiver dados, retorna o próprio df.
    Caso contrário, marca elevação como NaN.

    Args:
        df: DataFrame com coluna 'ele'.

    Returns:
        DataFrame com coluna 'ele' (pode conter NaN se não houver dados).
    """
    if "ele" not in df.columns:
        df["ele"] = np.nan
    return df


def get_elevation_from_api(df: pd.DataFrame,
                           batch_size: int = 100,
                           timeout: int = 10) -> pd.DataFrame:
    """
    Consulta a API Open-Elevation para obter altitudes.

    Útil quando o GPX não contém dados de elevação.
    A API é gratuita mas tem rate limit — use com moderação.

    Args:
        df: DataFrame com colunas 'lat' e 'lon'.
        batch_size: Máximo de pontos por requisição.
        timeout: Timeout da requisição HTTP em segundos.

    Returns:
        DataFrame com coluna 'ele' preenchida via API.
        Se a API falhar, mantém os valores originais.
    """
    if "ele" not in df.columns:
        df["ele"] = np.nan

    # Pula se já tem elevação
    if df["ele"].notna().sum() > len(df) * 0.5:
        return df

    url = "https://api.open-elevation.com/api/v1/lookup"

    # Prepara lotes (batch)
    for i in range(0, len(df), batch_size):
        lote = df.iloc[i : i + batch_size]
        locations = [
            {"latitude": round(row["lat"], 6), "longitude": round(row["lon"], 6)}
            for _, row in lote.iterrows()
        ]

        try:
            resp = requests.post(url, json={"locations": locations}, timeout=timeout)
            resp.raise_for_status()
            dados = resp.json()

            elevacoes = [p["elevation"] for p in dados.get("results", [])]
            for j, elev in enumerate(elevacoes):
                idx = lote.index[j]
                if pd.isna(df.at[idx, "ele"]):
                    df.at[idx, "ele"] = float(elev)
        except (requests.RequestException, ValueError, KeyError):
            # Fallback silencioso — mantém elevação original
            pass

    return df


def calculate_grades(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula a inclinação percentual entre pontos consecutivos.

    Grade (%) = (Δelevação / Δdistância_horizontal) × 100

    Args:
        df: DataFrame com colunas 'lat', 'lon', 'ele' e
            'dist_acumulada_km' (opcional).

    Returns:
        DataFrame com coluna adicional 'grade_pct'.
    """
    if "ele" not in df.columns or df["ele"].isna().all():
        df["grade_pct"] = 0.0
        return df

    # Haversine entre pontos consecutivos para distância horizontal
    from metrics import _haversine

    lats = df["lat"].to_numpy()
    lons = df["lon"].to_numpy()
    eles = df["ele"].to_numpy()

    dists = _haversine(lats[:-1], lons[:-1], lats[1:], lons[1:])
    dists = np.insert(dists, 0, 0)  # primeiro ponto sem deslocamento

    Δele = np.diff(eles, prepend=eles[0])
    # Evita divisão por zero
    with np.errstate(divide="ignore", invalid="ignore"):
        grades = np.where(dists > 0.5, (Δele / dists) * 100, 0.0)
        grades = np.nan_to_num(grades, nan=0.0, posinf=0.0, neginf=0.0)

    df["grade_pct"] = grades
    return df


def classify_segments(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classifica cada ponto do percurso em 5 categorias de inclinação.

    Args:
        df: DataFrame com coluna 'grade_pct'.

    Returns:
        DataFrame com coluna adicional 'classificacao'.
    """
    if "grade_pct" not in df.columns:
        df = calculate_grades(df)

    condicoes = [
        (df["grade_pct"] < -8),
        (df["grade_pct"] >= -8) & (df["grade_pct"] < -3),
        (df["grade_pct"] >= -3) & (df["grade_pct"] <= 3),
        (df["grade_pct"] > 3) & (df["grade_pct"] <= 8),
        (df["grade_pct"] > 8),
    ]
    classes = [
        "Descida forte ⬇️",
        "Descida moderada ↘️",
        "Plano ➡️",
        "Subida moderada ↗️",
        "Subida forte ⬆️",
    ]

    df["classificacao"] = np.select(condicoes, classes, default="Plano ➡️")
    return df


def resumo_elevacao(df: pd.DataFrame) -> dict:
    """
    Retorna um resumo dos dados de elevação.

    Args:
        df: DataFrame com colunas 'ele', 'grade_pct' e 'classificacao'.

    Returns:
        Dicionário com estatísticas de elevação e distribuição de inclinações.
    """
    if "grade_pct" not in df.columns:
        df = calculate_grades(df)
    if "classificacao" not in df.columns:
        df = classify_segments(df)

    resumo: dict = {}

    if "ele" in df.columns and df["ele"].notna().any():
        elev = df["ele"].dropna()
        resumo["maxima_m"] = round(float(elev.max()), 1)
        resumo["minima_m"] = round(float(elev.min()), 1)
        resumo["media_m"] = round(float(elev.mean()), 1)
    else:
        resumo["maxima_m"] = None
        resumo["minima_m"] = None
        resumo["media_m"] = None

    resumo["distribuicao"] = (
        df["classificacao"].value_counts().to_dict()
    )

    return resumo
