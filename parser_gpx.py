"""
Parser para arquivos GPX de corrida.

Extrai pontos (lat, lon, elevação, timestamp, frequência cardíaca,
cadência) e retorna um DataFrame do pandas.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import gpxpy
import pandas as pd


def parse_gpx(caminho: Union[str, Path]) -> pd.DataFrame:
    """
    Lê um arquivo GPX e retorna um DataFrame com os pontos da rota.

    Colunas do DataFrame:
        lat, lon, ele, tempo, hr (FC), cad (cadência)

    Retorna DataFrame vazio se o GPX não contiver tracks.
    """
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    with open(caminho, "r", encoding="utf-8") as f:
        gpx = gpxpy.parse(f)

    pontos: list[dict] = []

    for track in gpx.tracks:
        for segment in track.segments:
            for ponto in segment.points:
                registro: dict[str, Optional[float | datetime | str]] = {
                    "lat": ponto.latitude,
                    "lon": ponto.longitude,
                    "ele": ponto.elevation,
                    "tempo": ponto.time if ponto.time else None,
                    "hr": None,
                    "cad": None,
                }

                # Extensões (HR, cadência) — formato comum Garmin/Suunto
                if ponto.extensions:
                    for ext in ponto.extensions:
                        # Frequência cardíaca
                        hr = _extrair_valor_ext(ext, "gpxtpx:TrackPointExtension", "gpxtpx:hr")
                        if hr is not None:
                            registro["hr"] = float(hr)
                        # Cadência
                        cad = _extrair_valor_ext(ext, "gpxtpx:TrackPointExtension", "gpxtpx:cad")
                        if cad is not None:
                            registro["cad"] = float(cad)

                pontos.append(registro)

    if not pontos:
        return pd.DataFrame(columns=["lat", "lon", "ele", "tempo", "hr", "cad"])

    df = pd.DataFrame(pontos)

    # Converte coluna tempo para datetime timezone-aware
    if df["tempo"].notna().any():
        df["tempo"] = pd.to_datetime(df["tempo"], utc=True)

    return df


def parse_gpx_upload(conteudo: bytes) -> pd.DataFrame:
    """
    Lê um GPX a partir de bytes (ex.: upload do Streamlit).

    Args:
        conteudo: Conteúdo binário do arquivo GPX.

    Returns:
        DataFrame com os pontos extraídos.
    """
    texto = conteudo.decode("utf-8")
    gpx = gpxpy.parse(texto)

    pontos: list[dict] = []

    for track in gpx.tracks:
        for segment in track.segments:
            for ponto in segment.points:
                registro: dict[str, Optional[float | datetime | str]] = {
                    "lat": ponto.latitude,
                    "lon": ponto.longitude,
                    "ele": ponto.elevation,
                    "tempo": ponto.time if ponto.time else None,
                    "hr": None,
                    "cad": None,
                }

                if ponto.extensions:
                    for ext in ponto.extensions:
                        hr = _extrair_valor_ext(ext, "gpxtpx:TrackPointExtension", "gpxtpx:hr")
                        if hr is not None:
                            registro["hr"] = float(hr)
                        cad = _extrair_valor_ext(ext, "gpxtpx:TrackPointExtension", "gpxtpx:cad")
                        if cad is not None:
                            registro["cad"] = float(cad)

                pontos.append(registro)

    if not pontos:
        return pd.DataFrame(columns=["lat", "lon", "ele", "tempo", "hr", "cad"])

    df = pd.DataFrame(pontos)
    if df["tempo"].notna().any():
        df["tempo"] = pd.to_datetime(df["tempo"], utc=True)

    return df


def _extrair_valor_ext(elemento, tag_container: str, tag_valor: str) -> Optional[float]:
    """
    Tenta extrair um valor numérico de uma tag XML dentro de extensão GPX.

    Percorre manualmente porque a estrutura varia entre dispositivos.
    """
    try:
        # Busca por namespace no próprio elemento
        for child in elemento.iter():
            tag_local = child.tag.split("}")[-1] if "}" in child.tag else child.tag
            if tag_local == tag_valor.split(":")[-1] and child.text:
                return float(child.text.strip())
    except Exception:
        pass
    return None


def resumo_gpx(df: pd.DataFrame) -> dict:
    """
    Retorna um resumo básico dos dados extraídos do GPX.

    Args:
        df: DataFrame retornado por parse_gpx ou parse_gpx_upload.

    Returns:
        Dicionário com número de pontos, duração, se tem FC, etc.
    """
    if df.empty:
        return {"pontos": 0, "tem_fc": False, "tem_cad": False}

    return {
        "pontos": len(df),
        "tem_fc": bool(df["hr"].notna().any()),
        "tem_cad": bool(df["cad"].notna().any()),
        "data_inicio": (
            df["tempo"].min().strftime("%d/%m/%Y %H:%M")
            if df["tempo"].notna().any()
            else "N/A"
        ),
        "data_fim": (
            df["tempo"].max().strftime("%d/%m/%Y %H:%M")
            if df["tempo"].notna().any()
            else "N/A"
        ),
    }
