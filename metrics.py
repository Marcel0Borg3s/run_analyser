"""
Cálculo de métricas de corrida a partir dos pontos do GPX.

Inclui: distância total (Haversine), pace, velocidade, tempo parado,
ganho/perda de elevação, splits por km e zonas de FC.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Optional

import numpy as np
import pandas as pd

from user_data import UserData


def _haversine(lat1: np.ndarray, lon1: np.ndarray,
               lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """
    Calcula distância em metros entre pares de pontos (fórmula de Haversine).

    Args:
        lat1, lon1: Arrays de latitudes/longitudes iniciais (em graus).
        lat2, lon2: Arrays de latitudes/longitudes finais (em graus).

    Returns:
        Array com distâncias em metros.
    """
    R = 6_371_000  # raio médio da Terra em metros
    φ1 = np.radians(lat1)
    φ2 = np.radians(lat2)
    Δφ = np.radians(lat2 - lat1)
    Δλ = np.radians(lon2 - lon1)

    a = np.sin(Δφ / 2) ** 2 + np.cos(φ1) * np.cos(φ2) * np.sin(Δλ / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def _fmt_timedelta(td: timedelta) -> str:
    """Formata timedelta como HH:MM:SS ou MM:SS."""
    total_seg = int(td.total_seconds())
    h, r = divmod(total_seg, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


def _fmt_pace(segundos_por_km: float) -> str:
    """Formata pace (min/km) no formato MM:SS."""
    if np.isnan(segundos_por_km) or segundos_por_km <= 0:
        return "—"
    m = int(segundos_por_km // 60)
    s = int(segundos_por_km % 60)
    return f"{m}:{s:02d}"


def calculate_metrics(df: pd.DataFrame,
                      usuario: Optional[UserData] = None) -> dict:
    """
    Calcula todas as métricas de corrida a partir do DataFrame de pontos.

    Args:
        df: DataFrame com colunas lat, lon, ele, tempo, hr.
        usuario: Instância de UserData (opcional, para zonas FC).

    Returns:
        Dicionário com todas as métricas calculadas.
    """
    if df.empty or len(df) < 2:
        return {"erro": "Dados insuficientes (mínimo 2 pontos)"}

    # ── Distância ───────────────────────────────────────────────────
    lats = df["lat"].to_numpy()
    lons = df["lon"].to_numpy()
    dists = _haversine(lats[:-1], lons[:-1], lats[1:], lons[1:])
    distancias = np.insert(dists, 0, 0)  # primeira distância = 0
    distancia_acumulada = np.cumsum(distancias)
    distancia_total_km = distancia_acumulada[-1] / 1000

    # ── Duração ─────────────────────────────────────────────────────
    tem_tempo = df["tempo"].notna().any()
    duracao_total_s: float = 0.0
    if tem_tempo:
        t_inicio = df["tempo"].iloc[0]
        t_fim = df["tempo"].iloc[-1]
        duracao_total_s = (t_fim - t_inicio).total_seconds()
    else:
        # Estima duração por 2s por ponto (fallback)
        duracao_total_s = len(df) * 2.0

    duracao_total = timedelta(seconds=duracao_total_s)

    # ── Pace médio ──────────────────────────────────────────────────
    pace_seg_km = duracao_total_s / distancia_total_km if distancia_total_km > 0 else float("inf")
    pace_medio = _fmt_pace(pace_seg_km)

    # ── Velocidade ──────────────────────────────────────────────────
    velocidade_media_kmh = (distancia_total_km / duracao_total_s * 3600) if duracao_total_s > 0 else 0.0

    # ── Paradas (velocidade < 0.5 km/h) ─────────────────────────────
    tempo_movimento_s = duracao_total_s
    tempo_total_parado_s = 0.0
    numero_paradas = 0
    parado_atual = False

    for i in range(1, len(distancias)):
        if tem_tempo and df["tempo"].iloc[i] is not None and df["tempo"].iloc[i - 1] is not None:
            dt = (df["tempo"].iloc[i] - df["tempo"].iloc[i - 1]).total_seconds()
        else:
            dt = 2.0
        if dt <= 0:
            continue
        vel_instantanea_kmh = (distancias[i] / 1000) / (dt / 3600)

        if vel_instantanea_kmh < 0.5:
            tempo_total_parado_s += dt
            if not parado_atual:
                numero_paradas += 1
                parado_atual = True
        else:
            parado_atual = False

    tempo_movimento_s = max(0, duracao_total_s - tempo_total_parado_s)
    pace_movimento_seg_km = tempo_movimento_s / distancia_total_km if distancia_total_km > 0 else float("inf")
    pace_movimento = _fmt_pace(pace_movimento_seg_km)

    # ── Elevação ────────────────────────────────────────────────────
    elevacao = df["ele"].dropna()
    ganho_elevacao = 0.0
    perda_elevacao = 0.0
    elevacao_max: Optional[float] = None
    elevacao_min: Optional[float] = None

    if len(elevacao) >= 2:
        ele_array = elevacao.to_numpy()
        diffs = np.diff(ele_array)
        # Elevação ainda não está na escala correta? Vamos usar diretamente
        # O GPX já fornece elevação em metros
        ganho_elevacao = float(np.sum(diffs[diffs > 0]))
        perda_elevacao = float(abs(np.sum(diffs[diffs < 0])))
        elevacao_max = float(elevacao.max())
        elevacao_min = float(elevacao.min())

    # ── Frequência cardíaca ─────────────────────────────────────────
    tem_fc = df["hr"].notna().any()
    fc_media: Optional[float] = None
    fc_max: Optional[float] = None
    fc_min: Optional[float] = None

    if tem_fc:
        hr_valid = df["hr"].dropna()
        fc_media = round(float(hr_valid.mean()), 0)
        fc_max = int(hr_valid.max())
        fc_min = int(hr_valid.min())

    # ── Resultado ───────────────────────────────────────────────────
    metrica = {
        "distancia_km": round(distancia_total_km, 2),
        "duracao_total": duracao_total,
        "duracao_total_s": duracao_total_s,
        "duracao_str": _fmt_timedelta(duracao_total),
        "pace_seg_km": pace_seg_km,
        "pace_medio": pace_medio,
        "velocidade_media_kmh": round(velocidade_media_kmh, 2),
        "tempo_movimento_s": tempo_movimento_s,
        "tempo_movimento_str": _fmt_timedelta(timedelta(seconds=tempo_movimento_s)),
        "tempo_parado_s": tempo_total_parado_s,
        "tempo_parado_str": _fmt_timedelta(timedelta(seconds=tempo_total_parado_s)),
        "numero_paradas": numero_paradas,
        "pace_movimento": pace_movimento,
        "ganho_elevacao_m": round(ganho_elevacao, 1),
        "perda_elevacao_m": round(perda_elevacao, 1),
        "elevacao_max_m": elevacao_max,
        "elevacao_min_m": elevacao_min,
        "fc_media": fc_media,
        "fc_max": fc_max,
        "fc_min": fc_min,
        "tem_fc": tem_fc,
    }

    # ── Zona de FC predominante ─────────────────────────────────────
    if tem_fc and usuario is not None and fc_media is not None:
        zona = usuario.zona_para_fc(fc_media)
        metrica["zona_fc"] = str(zona) if zona else "Fora das zonas"
    else:
        metrica["zona_fc"] = None

    # ── Adiciona distância acumulada ao df para splits ──────────────
    df["dist_acumulada_km"] = distancia_acumulada / 1000
    df["velocidade_kmh"] = np.where(
        distancias > 0,
        (distancias / 1000) / (distancias / (velocidade_media_kmh / 3.6 + 0.001) + 0.001) * 3.6,
        0.0,
    )

    return metrica


def por_split(df: pd.DataFrame, distancia_km: float = 1.0) -> pd.DataFrame:
    """
    Divide a corrida em segmentos de distância fixa (splits) e calcula
    métricas para cada segmento.

    Args:
        df: DataFrame com pontos e coluna 'dist_acumulada_km'.
        distancia_km: Tamanho de cada split em km (padrão: 1 km).

    Returns:
        DataFrame com colunas: split, distancia, tempo, pace, fc_media, ele_ganho.
    """
    if "dist_acumulada_km" not in df.columns:
        raise ValueError("DataFrame precisa da coluna 'dist_acumulada_km'. Execute calculate_metrics primeiro.")

    if df.empty:
        return pd.DataFrame()

    max_dist = df["dist_acumulada_km"].max()
    splits = []

    inicio = 0
    for i in range(0, int(max_dist // distancia_km)):
        fim = (i + 1) * distancia_km
        segmento = df[(df["dist_acumulada_km"] >= inicio) & (df["dist_acumulada_km"] < fim)]

        if segmento.empty:
            splits.append({"split": i + 1, "distancia_km": 0, "tempo_s": 0,
                           "pace": "—", "fc_media": None, "ele_ganho_m": 0})
            continue

        tempo_s = 0.0
        if segmento["tempo"].notna().any():
            t1 = segmento["tempo"].iloc[0]
            t2 = segmento["tempo"].iloc[-1]
            if pd.notna(t1) and pd.notna(t2):
                tempo_s = (t2 - t1).total_seconds()

        pace_s_km = tempo_s / distancia_km if tempo_s > 0 else 0

        fc = None
        if segmento["hr"].notna().any():
            fc = round(float(segmento["hr"].mean()), 0)

        ele_ganho = 0
        if segmento["ele"].notna().sum() >= 2:
            diffs = segmento["ele"].diff().dropna()
            ele_ganho = round(float(diffs[diffs > 0].sum()), 1)

        splits.append({
            "split": i + 1,
            "distancia_km": distancia_km,
            "tempo_s": tempo_s,
            "pace_seg_km": pace_s_km,
            "pace": _fmt_pace(pace_s_km) if tempo_s > 0 else "—",
            "fc_media": fc,
            "ele_ganho_m": ele_ganho,
        })

        inicio = fim

    # Último split (parcial)
    restante = max_dist - inicio
    if restante > 0.05:
        segmento = df[df["dist_acumulada_km"] >= inicio]
        if not segmento.empty:
            tempo_s = 0.0
            if segmento["tempo"].notna().any():
                t1 = segmento["tempo"].iloc[0]
                t2 = segmento["tempo"].iloc[-1]
                if pd.notna(t1) and pd.notna(t2):
                    tempo_s = (t2 - t1).total_seconds()

            pace_s_km = tempo_s / restante if tempo_s > 0 else 0

            fc = None
            if segmento["hr"].notna().any():
                fc = round(float(segmento["hr"].mean()), 0)

            ele_ganho = 0
            if segmento["ele"].notna().sum() >= 2:
                diffs = segmento["ele"].diff().dropna()
                ele_ganho = round(float(diffs[diffs > 0].sum()), 1)

            splits.append({
                "split": len(splits) + 1,
                "distancia_km": round(restante, 2),
                "tempo_s": tempo_s,
                "pace_seg_km": pace_s_km,
                "pace": _fmt_pace(pace_s_km) if tempo_s > 0 else "—",
                "fc_media": fc,
                "ele_ganho_m": ele_ganho,
            })

    return pd.DataFrame(splits)
