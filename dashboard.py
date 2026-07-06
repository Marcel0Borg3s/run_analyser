"""
Gráficos e visualizações para análise de corrida.

Gera gráficos Plotly (tema escuro) e mapas Folium interativos.
Todas as funções retornam objetos que podem ser renderizados no Streamlit.
"""

from __future__ import annotations

from typing import Optional

import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from user_data import UserData


# ── Template escuro personalizado para Plotly ───────────────────────

TEMPLATE_DARK = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#FAFAFA", size=12),
        title=dict(font=dict(size=16, color="#FAFAFA")),
        xaxis=dict(
            gridcolor="#333333",
            zerolinecolor="#444444",
            tickfont=dict(color="#BBBBBB"),
            title_font=dict(color="#FAFAFA"),
        ),
        yaxis=dict(
            gridcolor="#333333",
            zerolinecolor="#444444",
            tickfont=dict(color="#BBBBBB"),
            title_font=dict(color="#FAFAFA"),
        ),
        legend=dict(font=dict(color="#FAFAFA")),
        hoverlabel=dict(bgcolor="#1E2128", font=dict(color="#FAFAFA")),
    )
)


# ── Helper de formatação ───────────────────────────────────────────

def _fmt_pace(segundos_por_km: float) -> str:
    """Formata pace no estilo MM:SS."""
    if np.isnan(segundos_por_km) or segundos_por_km <= 0:
        return "—"
    m = int(segundos_por_km // 60)
    s = int(segundos_por_km % 60)
    return f"{m}:{s:02d}"


# ═══════════════════════════════════════════════════════════════════
# GRÁFICOS PLOTLY
# ═══════════════════════════════════════════════════════════════════


def plot_elevation_profile(df_pontos: pd.DataFrame) -> go.Figure:
    """
    Gráfico do perfil de elevação ao longo da distância acumulada,
    colorido por inclinação.

    Args:
        df_pontos: DataFrame com colunas 'dist_acumulada_km' e 'ele'.

    Returns:
        Figura Plotly.
    """
    if df_pontos.empty or "ele" not in df_pontos.columns or df_pontos["ele"].isna().all():
        fig = go.Figure()
        fig.update_layout(
            title="Perfil de Elevação",
            annotations=[dict(text="Sem dados de elevação", showarrow=False,
                              x=0.5, y=0.5, font=dict(color="#888"))],
            template=TEMPLATE_DARK,
        )
        return fig

    df = df_pontos.dropna(subset=["ele", "dist_acumulada_km"]).copy()

    # Calcula inclinação para colorir
    if "grade_pct" not in df.columns:
        from elevation import calculate_grades
        df = calculate_grades(df)

    # Cria gradiente de cores baseado na inclinação
    grade_norm = df["grade_pct"].clip(-10, 10) / 10  # normaliza entre -1 e 1

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["dist_acumulada_km"],
        y=df["ele"],
        mode="lines",
        name="Elevação",
        line=dict(color="#22c55e", width=2),
        fill="tozeroy",
        fillcolor="rgba(34, 197, 94, 0.1)",
        hovertemplate="<b>%{x:.2f} km</b><br>%{y:.1f} m<extra></extra>",
    ))

    # Preenche área com gradiente baseado em inclinação
    hovertext = [
        f"{d:.2f} km | {e:.1f} m | {g:.1f}%"
        for d, e, g in zip(df["dist_acumulada_km"], df["ele"], df["grade_pct"])
    ]

    fig.add_trace(go.Scatter(
        x=df["dist_acumulada_km"],
        y=df["ele"],
        mode="markers",
        marker=dict(
            size=3,
            color=df["grade_pct"],
            colorscale=[[0, "#3b82f6"], [0.25, "#22c55e"],
                        [0.5, "#eab308"], [0.75, "#f97316"], [1, "#ef4444"]],
            colorbar=dict(title="Inclinação (%)", thickness=15),
            showscale=True,
        ),
        name="Pontos",
        hovertext=hovertext,
        hoverinfo="text",
        showlegend=False,
    ))

    fig.update_layout(
        title=dict(text="Perfil de Elevação", x=0.5),
        xaxis_title="Distância (km)",
        yaxis_title="Altitude (m)",
        template=TEMPLATE_DARK,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        height=350,
    )

    return fig


def plot_pace_chart(df_split: pd.DataFrame) -> go.Figure:
    """
    Gráfico de barras do pace por split (km).

    Args:
        df_split: DataFrame com colunas 'split', 'pace_seg_km'.

    Returns:
        Figura Plotly.
    """
    if df_split.empty or "pace_seg_km" not in df_split.columns:
        fig = go.Figure()
        fig.update_layout(
            title="Ritmo por KM",
            annotations=[dict(text="Sem dados de split", showarrow=False,
                              x=0.5, y=0.5, font=dict(color="#888"))],
        )
        return fig

    df = df_split[df_split["pace_seg_km"] > 0].copy()

    if df.empty:
        fig = go.Figure()
        fig.update_layout(title="Ritmo por KM")
        return fig

    # Cores baseadas no pace (mais rápido = verde, mais lento = vermelho)
    pace_max = df["pace_seg_km"].max()
    pace_min = df["pace_seg_km"].min()
    pace_range = max(pace_max - pace_min, 1)

    # Normaliza: 0 = verde (rápido), 1 = vermelho (lento)
    norm = (df["pace_seg_km"] - pace_min) / pace_range
    cores = [f"rgb({int(220 * n + 40)}, {int(255 * (1 - n))}, {int(50 * n + 50)})"
             for n in norm]

    textos = [_fmt_pace(p) for p in df["pace_seg_km"]]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df["split"],
        y=df["pace_seg_km"],
        marker_color=cores,
        text=textos,
        textposition="outside",
        textfont=dict(color="#FAFAFA", size=11),
        hovertemplate="KM %{x}<br>Pace: %{text}<extra></extra>",
        name="Pace",
    ))

    # Linha do pace médio
    pace_medio = df["pace_seg_km"].mean()
    fig.add_hline(
        y=pace_medio,
        line_dash="dash",
        line_color="#22c55e",
        annotation_text=f"Médio: {_fmt_pace(pace_medio)}",
        annotation_font=dict(color="#22c55e"),
    )

    fig.update_layout(
        title=dict(text="Ritmo por KM", x=0.5),
        xaxis_title="KM",
        yaxis_title="Pace (s/km)",
        template=TEMPLATE_DARK,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        height=350,
        yaxis=dict(
            autorange="reversed",  # pace menor (mais rápido) fica em cima
        ),
    )

    return fig


def plot_heart_rate_zones(df_pontos: pd.DataFrame,
                          usuario: UserData) -> go.Figure:
    """
    Gráfico de pizza das zonas de FC percorridas durante o treino.

    Args:
        df_pontos: DataFrame com coluna 'hr'.
        usuario: Instância de UserData com zonas de FC.

    Returns:
        Figura Plotly.
    """
    if df_pontos.empty or "hr" not in df_pontos.columns or df_pontos["hr"].isna().all():
        fig = go.Figure()
        fig.update_layout(
            title="Zonas de Frequência Cardíaca",
            annotations=[dict(text="Sem dados de FC", showarrow=False,
                              x=0.5, y=0.5, font=dict(color="#888"))],
            template=TEMPLATE_DARK,
        )
        return fig

    hr = df_pontos["hr"].dropna()
    zonas = usuario.zonas_fc()

    contagem = {}
    for zona in zonas:
        contagem[zona.nome] = int(((hr >= zona.minimo) & (hr <= zona.maximo)).sum())

    # Remove zonas não percorridas
    contagem = {k: v for k, v in contagem.items() if v > 0}

    if not contagem:
        fig = go.Figure()
        fig.update_layout(
            title="Zonas de Frequência Cardíaca",
            annotations=[dict(text="FC fora das zonas calculadas", showarrow=False,
                              x=0.5, y=0.5, font=dict(color="#888"))],
            template=TEMPLATE_DARK,
        )
        return fig

    cores = [z.cor for z in zonas if z.nome in contagem]

    fig = go.Figure()

    fig.add_trace(go.Pie(
        labels=list(contagem.keys()),
        values=list(contagem.values()),
        marker=dict(colors=cores),
        textinfo="label+percent",
        textfont=dict(color="#FAFAFA", size=11),
        hovertemplate="%{label}<br>%{value} pontos (%{percent})<extra></extra>",
        hole=0.4,
    ))

    fig.update_layout(
        title=dict(text="Zonas de Frequência Cardíaca", x=0.5),
        template=TEMPLATE_DARK,
        margin=dict(l=20, r=20, t=40, b=20),
        height=350,
        showlegend=False,
    )

    return fig


def plot_heart_rate_evolution(df_pontos: pd.DataFrame) -> go.Figure:
    """
    Gráfico de linha da FC ao longo da distância.

    Args:
        df_pontos: DataFrame com colunas 'dist_acumulada_km' e 'hr'.

    Returns:
        Figura Plotly.
    """
    if df_pontos.empty or "hr" not in df_pontos.columns or df_pontos["hr"].isna().all():
        fig = go.Figure()
        fig.update_layout(
            title="Evolução da Frequência Cardíaca",
            annotations=[dict(text="Sem dados de FC", showarrow=False,
                              x=0.5, y=0.5, font=dict(color="#888"))],
            template=TEMPLATE_DARK,
        )
        return fig

    df = df_pontos.dropna(subset=["hr", "dist_acumulada_km"]).copy()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["dist_acumulada_km"],
        y=df["hr"],
        mode="lines",
        name="FC",
        line=dict(color="#ef4444", width=2),
        fill="tozeroy",
        fillcolor="rgba(239, 68, 68, 0.1)",
        hovertemplate="<b>%{x:.2f} km</b><br>%{y:.0f} bpm<extra></extra>",
    ))

    # FC média
    fc_media = df["hr"].mean()
    fig.add_hline(
        y=fc_media,
        line_dash="dash",
        line_color="#f97316",
        annotation_text=f"Média: {fc_media:.0f} bpm",
        annotation_font=dict(color="#f97316"),
    )

    fig.update_layout(
        title=dict(text="Evolução da Frequência Cardíaca", x=0.5),
        xaxis_title="Distância (km)",
        yaxis_title="FC (bpm)",
        template=TEMPLATE_DARK,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        height=350,
    )

    return fig


def plot_speed_chart(df_pontos: pd.DataFrame) -> go.Figure:
    """
    Gráfico da velocidade ao longo do percurso.

    Args:
        df_pontos: DataFrame com colunas 'dist_acumulada_km' e
                   'velocidade_kmh' (calculada em metrics.py).

    Returns:
        Figura Plotly.
    """
    if df_pontos.empty or "velocidade_kmh" not in df_pontos.columns:
        fig = go.Figure()
        fig.update_layout(
            title="Velocidade",
            annotations=[dict(text="Sem dados", showarrow=False,
                              x=0.5, y=0.5, font=dict(color="#888"))],
            template=TEMPLATE_DARK,
        )
        return fig

    df = df_pontos.dropna(subset=["velocidade_kmh", "dist_acumulada_km"]).copy()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["dist_acumulada_km"],
        y=df["velocidade_kmh"],
        mode="lines",
        name="Velocidade",
        line=dict(color="#3b82f6", width=2),
        fill="tozeroy",
        fillcolor="rgba(59, 130, 246, 0.1)",
        hovertemplate="<b>%{x:.2f} km</b><br>%{y:.1f} km/h<extra></extra>",
    ))

    vel_media = df["velocidade_kmh"].mean()
    fig.add_hline(
        y=vel_media,
        line_dash="dash",
        line_color="#3b82f6",
        annotation_text=f"Média: {vel_media:.1f} km/h",
        annotation_font=dict(color="#3b82f6"),
    )

    fig.update_layout(
        title=dict(text="Velocidade", x=0.5),
        xaxis_title="Distância (km)",
        yaxis_title="Velocidade (km/h)",
        template=TEMPLATE_DARK,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        height=300,
    )

    return fig


# ═══════════════════════════════════════════════════════════════════
# MAPA FOLIUM
# ═══════════════════════════════════════════════════════════════════


def create_route_map(df_pontos: pd.DataFrame,
                     metricas: Optional[dict] = None) -> folium.Map:
    """
    Cria um mapa interativo Folium com a rota da corrida.

    Características:
    - Rota colorida por pace (verde = rápido, vermelho = lento)
    - Marcador verde no início ("Partida")
    - Marcador vermelho no fim ("Chegada")
    - Marcadores a cada km
    - Tiles CartoDB dark

    Args:
        df_pontos: DataFrame com colunas 'lat', 'lon'.
        metricas: Opcional, dicionário com métricas para enriquecer o popup.

    Returns:
        Objeto folium.Map.
    """
    if df_pontos.empty or "lat" not in df_pontos.columns:
        # Mapa vazio centrado em localização padrão
        return folium.Map(
            location=[-15.8, -47.9],
            zoom_start=4,
            tiles="cartodb dark_matter",
            control_scale=True,
        )

    df = df_pontos.dropna(subset=["lat", "lon"]).copy()

    if df.empty:
        return folium.Map(
            location=[-15.8, -47.9],
            zoom_start=4,
            tiles="cartodb dark_matter",
            control_scale=True,
        )

    lat_center = df["lat"].mean()
    lon_center = df["lon"].mean()

    mapa = folium.Map(
        location=[lat_center, lon_center],
        zoom_start=15,
        tiles="cartodb dark_matter",
        control_scale=True,
        zoom_control=True,
        scrollWheelZoom=True,
    )

    # ── Rota colorida por pace ──
    locations = list(zip(df["lat"], df["lon"]))

    # Divide em segmentos para colorir
    # Usa velocidade se disponível para colorir
    if "velocidade_kmh" in df.columns:
        vel = df["velocidade_kmh"].ffill()
        max_vel = vel.max() if vel.max() > 0 else 10
        for i in range(len(locations) - 1):
            v = vel.iloc[i] if i < len(vel) else vel.iloc[-1]
            # Normaliza velocidade: 0=lento(vermelho), 1=rápido(verde)
            ratio = min(max(v / max_vel, 0.1), 0.9)
            r = int(255 * (1 - ratio))
            g = int(255 * ratio)
            cor = f"#{r:02x}{g:02x}40"

            folium.PolyLine(
                locations=[locations[i], locations[i + 1]],
                color=cor,
                weight=4,
                opacity=0.8,
            ).add_to(mapa)
    else:
        # Rota única
        folium.PolyLine(
            locations=locations,
            color="#22c55e",
            weight=4,
            opacity=0.8,
        ).add_to(mapa)

    # ── Marcador de Partida ──
    inicio = locations[0]
    folium.Marker(
        location=[inicio[0], inicio[1]],
        popup="🏁 <b>Partida</b>",
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
    ).add_to(mapa)

    # ── Marcador de Chegada ──
    fim = locations[-1]
    texto_chegada = "<b>🏁 Chegada</b>"
    if metricas:
        texto_chegada += f"<br>{metricas.get('distancia_km', '')} km"
        texto_chegada += f"<br>Pace: {metricas.get('pace_medio', '')}"
    folium.Marker(
        location=[fim[0], fim[1]],
        popup=texto_chegada,
        icon=folium.Icon(color="red", icon="flag-checkered", prefix="fa"),
    ).add_to(mapa)

    # ── Marcadores a cada km ──
    if "dist_acumulada_km" in df.columns:
        km_markers = df[df["dist_acumulada_km"] % 1 < 0.01].copy()
        # Pega o primeiro ponto de cada km
        km_markers = km_markers.groupby(df["dist_acumulada_km"].astype(int)).first().reset_index()

        for _, row in km_markers.iterrows():
            km = int(row["dist_acumulada_km"])
            if km <= 0:
                continue
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=6,
                color="#eab308",
                fill=True,
                fill_color="#eab308",
                fill_opacity=0.7,
                popup=f"<b>KM {km}</b>",
            ).add_to(mapa)

    # ── Fullscreen ──
    folium.LayerControl().add_to(mapa)

    return mapa


# ═══════════════════════════════════════════════════════════════════
# GRÁFICO DE EVOLUÇÃO (histórico)
# ═══════════════════════════════════════════════════════════════════


def plot_historico_evolucao(df_historico: pd.DataFrame) -> go.Figure:
    """
    Gráfico de evolução do pace ao longo do tempo (histórico de treinos).

    Args:
        df_historico: DataFrame com colunas 'data' (datetime) e
                     'pace_seg_km' (float, segundos por km).

    Returns:
        Figura Plotly.
    """
    if df_historico.empty or "pace_seg_km" not in df_historico.columns:
        fig = go.Figure()
        fig.update_layout(
            title="Evolução do Pace",
            annotations=[dict(text="Sem dados históricos", showarrow=False,
                              x=0.5, y=0.5, font=dict(color="#888"))],
            template=TEMPLATE_DARK,
        )
        return fig

    df = df_historico.dropna(subset=["pace_seg_km"]).copy()
    if df.empty:
        return fig

    # Converte pace para minutos
    pace_min = df["pace_seg_km"] / 60

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df["data"],
        y=pace_min,
        mode="lines+markers",
        name="Pace",
        line=dict(color="#22c55e", width=2),
        marker=dict(size=8, color="#22c55e", symbol="circle"),
        text=[_fmt_pace(p) for p in df["pace_seg_km"]],
        hovertemplate="%{x|%d/%m/%Y}<br>Pace: %{text}<extra></extra>",
    ))

    # Média móvel (3 pontos)
    if len(df) >= 3:
        media_movel = pace_min.rolling(3, min_periods=1).mean()
        fig.add_trace(go.Scatter(
            x=df["data"],
            y=media_movel,
            mode="lines",
            name="Média Móvel (3)",
            line=dict(color="#eab308", width=2, dash="dot"),
            opacity=0.7,
        ))

    fig.update_layout(
        title=dict(text="Evolução do Pace ao Longo do Tempo", x=0.5),
        xaxis_title="Data",
        yaxis_title="Pace (min/km)",
        template=TEMPLATE_DARK,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        height=350,
        yaxis=dict(autorange="reversed"),
    )

    return fig


def plot_historico_distancia(df_historico: pd.DataFrame) -> go.Figure:
    """
    Gráfico de barras da distância dos treinos ao longo do tempo.

    Args:
        df_historico: DataFrame com colunas 'data' e 'distancia_km'.

    Returns:
        Figura Plotly.
    """
    if df_historico.empty or "distancia_km" not in df_historico.columns:
        fig = go.Figure()
        fig.update_layout(
            title="Distância dos Treinos",
            annotations=[dict(text="Sem dados", showarrow=False,
                              x=0.5, y=0.5, font=dict(color="#888"))],
            template=TEMPLATE_DARK,
        )
        return fig

    df = df_historico.dropna(subset=["distancia_km", "data"]).copy()
    if df.empty:
        return fig

    cores = ["#22c55e" if d > df["distancia_km"].median() else "#3b82f6"
             for d in df["distancia_km"]]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=df["data"],
        y=df["distancia_km"],
        marker_color=cores,
        text=[f"{d:.2f}" for d in df["distancia_km"]],
        textposition="outside",
        textfont=dict(size=9),
        hovertemplate="%{x|%d/%m/%Y}<br>%{y:.2f} km<extra></extra>",
        name="Distância",
    ))

    fig.update_layout(
        title=dict(text="Distância dos Treinos", x=0.5),
        xaxis_title="Data",
        yaxis_title="Distância (km)",
        template=TEMPLATE_DARK,
        hovermode="x unified",
        margin=dict(l=20, r=20, t=40, b=20),
        height=300,
    )

    return fig
