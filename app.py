"""
Aplicação Streamlit para análise de corridas a partir de arquivos GPX.

Funcionalidades:
- Upload e parse de arquivos GPX
- Cálculo de métricas (distância, pace, FC, elevação, paradas)
- Mapa interativo da rota
- Perfil de elevação e inclinações
- Splits por KM com pace
- Análise por IA (OpenRouter) ou local
- Histórico de treinos com gráficos de evolução
"""

from __future__ import annotations

import csv
import os
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# ── Configuração da página (deve ser a primeira chamada Streamlit) ──
st.set_page_config(
    page_title="Run Analyzer — Marcelo Borges",
    page_icon="🏃",
    layout="wide",
)

# Carrega variáveis de ambiente (.env)
load_dotenv()

# ── Módulos do projeto ──────────────────────────────────────────────
from user_data import UserData, get_usuario, atualizar_usuario
from parser_gpx import parse_gpx_upload, resumo_gpx
from metrics import calculate_metrics, por_split
from elevation import calculate_grades, classify_segments, resumo_elevacao
from ai_analysis import analyze_run
from dashboard import (
    plot_elevation_profile,
    plot_pace_chart,
    plot_heart_rate_zones,
    plot_heart_rate_evolution,
    plot_speed_chart,
    create_route_map,
    plot_historico_evolucao,
    plot_historico_distancia,
)

# ── Constantes ──────────────────────────────────────────────────────
DATA_DIR = Path.home() / ".run_analyzer"
HISTORICO_FILE = DATA_DIR / "historico.csv"
session = st.session_state


# ═══════════════════════════════════════════════════════════════════
# FUNÇÕES AUXILIARES
# ═══════════════════════════════════════════════════════════════════


def _fmt_num(valor: float, casas: int = 2) -> str:
    """Formata número no padrão brasileiro (vírgula decimal)."""
    return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _carregar_historico() -> pd.DataFrame:
    """Carrega o histórico de treinos do CSV."""
    if HISTORICO_FILE.exists():
        try:
            df = pd.read_csv(HISTORICO_FILE, parse_dates=["data"])
            return df
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def _salvar_historico(registro: dict) -> None:
    """Adiciona um treino ao histórico CSV."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    arquivo = HISTORICO_FILE
    existe = arquivo.exists()

    with open(arquivo, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(registro.keys()))
        if not existe:
            writer.writeheader()
        writer.writerow(registro)


# ═══════════════════════════════════════════════════════════════════
# CSS CUSTOMIZADO
# ═══════════════════════════════════════════════════════════════════

st.markdown("""
<style>
    /* Tema escuro consistente */
    .stApp {
        background-color: #0E1117;
    }

    /* Cards de métricas */
    .metric-card {
        background: linear-gradient(135deg, #1E2128 0%, #2A2D35 100%);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: transform 0.1s ease;
    }
    .metric-card:hover {
        transform: translateY(-1px);
        border-color: #555;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        margin: 4px 0 2px 0;
    }
    .metric-label {
        font-size: 0.8rem;
        color: #AAAAAA;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-unit {
        font-size: 0.9rem;
        color: #888888;
        font-weight: 400;
    }

    /* Avatar circular */
    .avatar-circle {
        width: 80px;
        height: 80px;
        background: linear-gradient(135deg, #22c55e, #16a34a);
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 28px;
        font-weight: 700;
        color: white;
        margin: 0 auto 12px auto;
        box-shadow: 0 4px 16px rgba(34, 197, 94, 0.3);
    }

    /* Zonas FC */
    .zona-item {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 4px 0;
        font-size: 0.85rem;
    }
    .zona-bullet {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        flex-shrink: 0;
    }

    /* Tabs personalizadas */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background-color: #1E2128;
        border-radius: 8px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        padding: 8px 16px;
        font-size: 0.85rem;
    }

    /* File uploader */
    .stFileUploader {
        border: 2px dashed #333;
        border-radius: 12px;
        padding: 20px;
        background: #1E2128;
    }

    hr {
        border-color: #333;
        margin: 16px 0;
    }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# SIDEBAR — Perfil do Usuário
# ═══════════════════════════════════════════════════════════════════

usuario = get_usuario()

with st.sidebar:
    st.markdown(
        f'<div class="avatar-circle">{usuario.iniciais}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(f"### {usuario.nome}")
    idade = usuario.get_idade()
    imc = usuario.imc()

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Idade", f"{idade} anos")
        st.metric("Altura", f"{usuario.altura_m:.2f} m")
    with col2:
        st.metric("Peso", f"{usuario.peso_kg:.0f} kg")
        st.metric("IMC", f"{_fmt_num(imc, 1)}", help=usuario.classificacao_imc())

    st.divider()

    # ── Zonas de FC ──
    st.markdown("#### Zonas de FC")
    fcm = usuario.fc_maxima()
    st.caption(f"FC Máxima (Tanaka): **{fcm} bpm**")

    for zona in usuario.zonas_fc():
        st.markdown(
            f'<div class="zona-item">'
            f'<div class="zona-bullet" style="background:{zona.cor}"></div>'
            f'<span>{zona.nome}</span>'
            f'<span style="color:#888;margin-left:auto;">{zona.minimo}–{zona.maximo}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Upload GPX ──
    st.markdown("#### 📂 Carregar Treino")
    gpx_file = st.file_uploader(
        "Selecione o arquivo GPX",
        type=["gpx"],
        label_visibility="collapsed",
        help="Arquivo GPX exportado do seu relógio/celular",
    )

    # ── API Key OpenRouter ──
    st.divider()
    with st.expander("🔑 API Key (opcional)"):
        api_key = st.text_input(
            "OpenRouter API Key",
            type="password",
            value=os.getenv("OPENROUTER_API_KEY", ""),
            help="Para análise por IA. Obtenha em https://openrouter.ai/keys",
        )

    # ── Botão de configuração ──
    with st.expander("⚙️ Meus Dados"):
        novo_peso = st.number_input("Peso (kg)", 
                                     min_value=30.0, max_value=300.0,
                                     value=usuario.peso_kg, step=0.5)
        nova_altura = st.number_input("Altura (m)",
                                       min_value=1.0, max_value=2.5,
                                       value=usuario.altura_m, step=0.01)
        if st.button("Salvar Dados", use_container_width=True):
            atualizar_usuario(peso_kg=novo_peso, altura_m=nova_altura)
            st.success("✅ Dados atualizados!")
            st.rerun()


# ═══════════════════════════════════════════════════════════════════
# CONTEÚDO PRINCIPAL
# ═══════════════════════════════════════════════════════════════════

st.title("🏃 Run Analyzer")
st.caption("Análise completa dos seus treinos de corrida")

# ── Histórico na session ──
if "historico" not in session:
    session.historico = _carregar_historico()

# ── Processa GPX ──
if gpx_file is not None:
    # Cache do nome do arquivo para saber se é novo
    if "ultimo_gpx" not in session or session.ultimo_gpx != gpx_file.name:
        session.ultimo_gpx = gpx_file.name

        with st.spinner("🔄 Analisando treino..."):
            try:
                # Parse
                conteudo = gpx_file.getvalue()
                df_pontos = parse_gpx_upload(conteudo)

                if df_pontos.empty:
                    st.error("❌ Arquivo GPX inválido ou sem pontos de track.")
                    st.stop()

                # Métricas
                metricas = calculate_metrics(df_pontos, usuario)

                if "erro" in metricas:
                    st.error(f"❌ {metricas['erro']}")
                    st.stop()

                # Elevação e inclinação
                df_pontos = calculate_grades(df_pontos)
                df_pontos = classify_segments(df_pontos)

                # Splits
                df_split = por_split(df_pontos)

                # Análise IA
                analise = analyze_run(metricas, usuario.nome,
                                       api_key if api_key else None)

                # Salva no histórico
                registro = {
                    "data": (
                        df_pontos["tempo"].min().strftime("%Y-%m-%d %H:%M")
                        if df_pontos["tempo"].notna().any()
                        else datetime.now().strftime("%Y-%m-%d %H:%M")
                    ),
                    "distancia_km": metricas["distancia_km"],
                    "duracao_s": metricas["duracao_total_s"],
                    "pace_seg_km": metricas["pace_seg_km"],
                    "velocidade_media_kmh": metricas["velocidade_media_kmh"],
                    "fc_media": metricas.get("fc_media", ""),
                    "fc_max": metricas.get("fc_max", ""),
                    "ganho_elevacao_m": metricas["ganho_elevacao_m"],
                }
                _salvar_historico(registro)

                # Atualiza histórico da sessão
                session.historico = _carregar_historico()

                # Armazena na session
                session.df_pontos = df_pontos
                session.metricas = metricas
                session.df_split = df_split
                session.analise = analise
                session.gpx_ok = True

            except Exception as e:
                st.error(f"❌ Erro ao processar GPX: {e}")
                session.gpx_ok = False

    # ── Renderiza resultados se disponíveis ──
    if session.get("gpx_ok"):
        metricas = session.metricas
        df_pontos = session.df_pontos
        df_split = session.df_split
        analise = session.analise

        # ════════════════════════════════════════════════
        # LINHA DE MÉTRICAS (cards)
        # ════════════════════════════════════════════════

        st.markdown("### 📊 Resumo do Treino")

        cols = st.columns(6)
        with cols[0]:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">Distância</div>'
                f'<div class="metric-value">{_fmt_num(metricas["distancia_km"])} <span class="metric-unit">km</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cols[1]:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">Duração</div>'
                f'<div class="metric-value">{metricas["duracao_str"]} <span class="metric-unit"></span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cols[2]:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">Pace Médio</div>'
                f'<div class="metric-value">{metricas["pace_medio"]} <span class="metric-unit">/km</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cols[3]:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">Velocidade</div>'
                f'<div class="metric-value">{_fmt_num(metricas["velocidade_media_kmh"], 1)} <span class="metric-unit">km/h</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cols[4]:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">FC Média</div>'
                f'<div class="metric-value">'
                f'{metricas["fc_media"] if metricas["fc_media"] else "—"}'
                f' <span class="metric-unit">bpm</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cols[5]:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">Elevação ▲</div>'
                f'<div class="metric-value">{_fmt_num(metricas["ganho_elevacao_m"], 1)} <span class="metric-unit">m</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # Métricas secundárias (linha 2)
        cols2 = st.columns(4)
        with cols2[0]:
            st.markdown(
                f'<div class="metric-card" style="padding:10px 16px">'
                f'<div class="metric-label">Tempo Parado</div>'
                f'<div class="metric-value" style="font-size:1.2rem">{metricas["tempo_parado_str"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cols2[1]:
            st.markdown(
                f'<div class="metric-card" style="padding:10px 16px">'
                f'<div class="metric-label">Paradas</div>'
                f'<div class="metric-value" style="font-size:1.2rem">{metricas["numero_paradas"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cols2[2]:
            st.markdown(
                f'<div class="metric-card" style="padding:10px 16px">'
                f'<div class="metric-label">Pace Movimento</div>'
                f'<div class="metric-value" style="font-size:1.2rem">{metricas["pace_movimento"]}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
        with cols2[3]:
            st.markdown(
                f'<div class="metric-card" style="padding:10px 16px">'
                f'<div class="metric-label">Elev. Máx</div>'
                f'<div class="metric-value" style="font-size:1.2rem">'
                f'{_fmt_num(metricas["elevacao_max_m"], 0) if metricas["elevacao_max_m"] else "—"} m'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.divider()

        # ════════════════════════════════════════════════
        # ABAS
        # ════════════════════════════════════════════════

        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "🗺️ Mapa",
            "⛰️ Elevação",
            "📏 Ritmo por KM",
            "💓 Frequência Cardíaca",
            "🤖 Análise IA",
            "📈 Evolução",
        ])

        with tab1:
            st.subheader("Percurso")
            with st.spinner("🔄 Gerando mapa..."):
                mapa = create_route_map(df_pontos, metricas)
            from streamlit_folium import st_folium
            st_folium(mapa, width=None, height=500, returned_objects=[])

        with tab2:
            col_a, col_b = st.columns([2, 1])
            with col_a:
                fig_elev = plot_elevation_profile(df_pontos)
                st.plotly_chart(fig_elev, use_container_width=True)
            with col_b:
                st.markdown("##### 📊 Estatísticas")
                elev_res = resumo_elevacao(df_pontos)
                if elev_res.get("maxima_m"):
                    st.metric("Altitude Máxima", f'{_fmt_num(elev_res["maxima_m"], 1)} m')
                    st.metric("Altitude Mínima", f'{_fmt_num(elev_res["minima_m"], 1)} m')
                    st.metric("Altitude Média", f'{_fmt_num(elev_res["media_m"], 1)} m')
                st.metric("Ganho Total", f'{_fmt_num(metricas["ganho_elevacao_m"], 1)} m')
                st.metric("Perda Total", f'{_fmt_num(metricas["perda_elevacao_m"], 1)} m')

                # Distribuição de inclinações
                if "distribuicao" in elev_res:
                    st.markdown("##### 🏔️ Inclinações")
                    for classe, qtd in sorted(elev_res["distribuicao"].items()):
                        pct = qtd / len(df_pontos) * 100
                        st.markdown(f"- {classe}: **{pct:.0f}%**")

        with tab3:
            if df_split is not None and not df_split.empty:
                fig_pace = plot_pace_chart(df_split)
                st.plotly_chart(fig_pace, use_container_width=True)

                # Tabela de splits
                st.markdown("##### 📋 Tabela de Splits")
                df_tabela = df_split[["split", "distancia_km", "pace", "fc_media", "ele_ganho_m"]].copy()
                df_tabela.columns = ["KM", "Distância (km)", "Pace", "FC Média", "Ganho Elev. (m)"]
                df_tabela["Distância (km)"] = df_tabela["Distância (km)"].apply(lambda x: _fmt_num(x))
                df_tabela["Ganho Elev. (m)"] = df_tabela["Ganho Elev. (m)"].apply(lambda x: _fmt_num(x, 1))
                df_tabela["FC Média"] = df_tabela["FC Média"].apply(
                    lambda x: f"{x:.0f}" if pd.notna(x) else "—"
                )
                st.dataframe(df_tabela, use_container_width=True, hide_index=True)
            else:
                st.info("Sem dados de split (distância muito curta).")

            # Gráfico de velocidade
            fig_speed = plot_speed_chart(df_pontos)
            st.plotly_chart(fig_speed, use_container_width=True)

        with tab4:
            if metricas.get("tem_fc"):
                col_fc1, col_fc2 = st.columns(2)
                with col_fc1:
                    fig_zones = plot_heart_rate_zones(df_pontos, usuario)
                    st.plotly_chart(fig_zones, use_container_width=True)
                with col_fc2:
                    fig_fc_evo = plot_heart_rate_evolution(df_pontos)
                    st.plotly_chart(fig_fc_evo, use_container_width=True)

                st.markdown("##### 💓 Resumo de FC")
                col_fc3 = st.columns(3)
                with col_fc3[0]:
                    st.metric("FC Média", f'{metricas["fc_media"]:.0f} bpm')
                with col_fc3[1]:
                    st.metric("FC Máxima", f'{metricas["fc_max"]} bpm')
                with col_fc3[2]:
                    st.metric("FC Mínima", f'{metricas["fc_min"]} bpm')
            else:
                st.info("ℹ️ Este arquivo GPX não contém dados de frequência cardíaca.")
                st.markdown("""
                **Para registrar FC no GPX:**
                - Use um relógio esportivo (Garmin, Polar, Coros, etc.)
                - Ou um aplicativo como Strava, RunKeeper, Adidas Running
                """)

        with tab5:
            st.subheader("🤖 Análise do Treino")
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #1E2128 0%, #2A2D35 100%);
                border: 1px solid #333;
                border-radius: 12px;
                padding: 24px;
                font-size: 1.1rem;
                line-height: 1.6;
                margin: 12px 0;
            ">
            {analise}
            </div>
            """, unsafe_allow_html=True)

            if api_key:
                st.caption("✨ Análise gerada por IA via OpenRouter")
            else:
                st.caption("📝 Análise local (adicione API Key na barra lateral para análise por IA)")

            st.divider()
            st.markdown("##### 📋 Dados Enviados para Análise")
            dados_ia = {
                "Distância": f'{_fmt_num(metricas["distancia_km"])} km',
                "Duração": metricas["duracao_str"],
                "Pace": f'{metricas["pace_medio"]} /km',
                "FC Média": f'{metricas["fc_media"]} bpm' if metricas["fc_media"] else "N/D",
                "Ganho Elevação": f'{_fmt_num(metricas["ganho_elevacao_m"], 1)} m',
                "Paradas": f'{metricas["numero_paradas"]} ({metricas["tempo_parado_str"]})',
            }
            for label, valor in dados_ia.items():
                st.markdown(f"- **{label}:** {valor}")

        with tab6:
            st.subheader("📈 Evolução dos Treinos")
            hist = session.historico

            if not hist.empty and len(hist) > 0:
                col_ev1, col_ev2 = st.columns(2)
                with col_ev1:
                    fig_ev_pace = plot_historico_evolucao(hist)
                    st.plotly_chart(fig_ev_pace, use_container_width=True)
                with col_ev2:
                    fig_ev_dist = plot_historico_distancia(hist)
                    st.plotly_chart(fig_ev_dist, use_container_width=True)

                # Estatísticas do histórico
                st.markdown("##### 📊 Estatísticas Gerais")
                col_est = st.columns(4)
                with col_est[0]:
                    st.metric("Total de Treinos", len(hist))
                with col_est[1]:
                    total_km = hist["distancia_km"].sum()
                    st.metric("Distância Total", f'{_fmt_num(total_km)} km')
                with col_est[2]:
                    if "pace_seg_km" in hist.columns and hist["pace_seg_km"].notna().any():
                        melhor_pace = hist["pace_seg_km"].min()
                        from metrics import _fmt_pace
                        st.metric("Melhor Pace", _fmt_pace(melhor_pace))
                with col_est[3]:
                    if "distancia_km" in hist.columns:
                        maior_dist = hist["distancia_km"].max()
                        st.metric("Maior Distância", f'{_fmt_num(maior_dist)} km')
            else:
                st.info("📭 Nenhum histórico de treinos ainda. Faça upload de um GPX para começar!")
                st.markdown("""
                Após analisar alguns treinos, aqui você verá:
                - 📈 Evolução do pace ao longo do tempo
                - 📊 Gráfico de distância por treino
                - 🏆 Estatísticas gerais acumuladas
                """)


else:
    # ── Tela inicial (sem GPX carregado) ──
    st.info("📂 Faça upload de um arquivo GPX na barra lateral para começar!")

    st.markdown("""
    ### 🚀 Como usar

    1. **Exporte o GPX** do seu relógio ou app de corrida
    2. **Faça upload** no painel lateral esquerdo
    3. **Veja a análise** completa com mapas, gráficos e métricas
    4. **Acompanhe a evolução** dos seus treinos ao longo do tempo

    ### ✨ Funcionalidades

    | Funcionalidade | Descrição |
    |---|---|
    | 🗺️ **Mapa do Percurso** | Rota interativa colorida por pace |
    | ⛰️ **Perfil de Elevação** | Gráfico com inclinações e altitude |
    | 📏 **Ritmo por KM** | Splits e pace por quilômetro |
    | 💓 **Frequência Cardíaca** | Zonas de treino e evolução da FC |
    | 🤖 **Análise por IA** | Feedback técnico e motivacional |
    | 📈 **Evolução** | Histórico e progresso ao longo do tempo |

    ### 📁 Estrutura do Projeto

    ```
    run_analyzer/
    ├── app.py            # Interface Streamlit
    ├── parser_gpx.py     # Leitura de arquivos GPX
    ├── metrics.py         # Cálculo de métricas
    ├── elevation.py       # Análise de elevação
    ├── ai_analysis.py     # Análise por IA
    ├── dashboard.py       # Gráficos e mapas
    └── user_data.py       # Dados pessoais
    ```
    """)

    # Histórico na tela inicial
    hist = session.historico
    if not hist.empty:
        st.divider()
        st.subheader("📈 Últimos Treinos")
        if len(hist) >= 2:
            col_init1, col_init2 = st.columns(2)
            with col_init1:
                fig_init_pace = plot_historico_evolucao(hist)
                st.plotly_chart(fig_init_pace, use_container_width=True)
            with col_init2:
                fig_init_dist = plot_historico_distancia(hist)
                st.plotly_chart(fig_init_dist, use_container_width=True)

        # Tabela dos últimos treinos
        ultimos = hist.sort_values("data", ascending=False).head(10)
        if not ultimos.empty and "data" in ultimos.columns:
            cols_tabela = {"data": "Data", "distancia_km": "Distância (km)", "pace_seg_km": "Pace"}
            if "fc_media" in ultimos.columns:
                cols_tabela["fc_media"] = "FC Média"
            if "ganho_elevacao_m" in ultimos.columns:
                cols_tabela["ganho_elevacao_m"] = "Elev. (m)"

            df_ultimos = ultimos[list(cols_tabela.keys())].copy()
            df_ultimos = df_ultimos.rename(columns=cols_tabela)

            if "Distância (km)" in df_ultimos.columns:
                df_ultimos["Distância (km)"] = df_ultimos["Distância (km)"].apply(
                    lambda x: _fmt_num(x) if pd.notna(x) else "—"
                )

            st.dataframe(df_ultimos, use_container_width=True, hide_index=True)


# ── Rodapé ──────────────────────────────────────────────────────────
st.divider()
st.caption(
    "🏃 Run Analyzer v1.0 — Desenvolvido com Python, Streamlit, Plotly & Folium"
    " — Dados salvos em ~/.run_analyzer/"
)
