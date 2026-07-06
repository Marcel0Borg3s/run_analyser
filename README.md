# 🏃 Run Analyzer

**Analisador pessoal de treinos de corrida a partir de arquivos GPX.**

Criei este projeto para registrar e analisar meus treinos diários de corrida. Ele lê arquivos GPX, calcula métricas, gera mapas interativos, gráficos de elevação, análise de frequência cardíaca e até análise por IA.

## ✨ Funcionalidades

- 📂 **Upload de GPX** — Carregue o arquivo exportado do seu relógio/app
- 📊 **Métricas completas** — Distância, pace, velocidade, FC, elevação, paradas
- 🗺️ **Mapa interativo** — Percurso colorido por pace com Folium + OpenStreetMap
- ⛰️ **Perfil de elevação** — Gráfico com inclinações e classificação de trechos
- 📏 **Splits por KM** — Pace e FC a cada quilômetro
- 💓 **Zonas de FC** — Distribuição do treino nas 5 zonas cardíacas
- 🤖 **Análise por IA** — Feedback técnico e motivacional (via OpenRouter ou local)
- 📈 **Histórico e evolução** — Gráficos de progresso ao longo do tempo
- 🌙 **Tema escuro** — Interface moderna com design escuro

## 🚀 Instalação

### 1. Clone ou crie o diretório

```bash
cd ~/projetos
mkdir run_analyzer && cd run_analyzer
```

### 2. Ambiente virtual

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Dependências

```bash
pip install -r requirements.txt
```

## ▶️ Como usar

```bash
cd run_analyzer
source .venv/bin/activate
streamlit run app.py
```

O navegador abrirá automaticamente em `http://localhost:8501`.

### Fluxo de uso

1. Na barra lateral, faça upload de um arquivo **.gpx**
2. Veja as métricas nos cards na página principal
3. Navegue pelas abas:
   - **🗺️ Mapa** — Percurso colorido
   - **⛰️ Elevação** — Perfil altimétrico
   - **📏 Ritmo** — Splits por KM + velocidade
   - **💓 FC** — Zonas cardíacas e evolução
   - **🤖 Análise IA** — Feedback do treino
   - **📈 Evolução** — Progresso histórico

### Análise por IA (opcional)

1. Crie uma conta em https://openrouter.ai/
2. Gere uma API Key
3. Cole na barra lateral (🔑 API Key)
4. A análise usará GPT-4o-mini (centavos por análise)

Sem API Key, o sistema usa análise local por templates.

## 📁 Estrutura do Projeto

```
run_analyzer/
├── app.py              # Interface Streamlit principal
├── parser_gpx.py       # Leitura de arquivos GPX
├── metrics.py          # Cálculo de métricas (Haversine, splits, etc.)
├── elevation.py        # Análise de elevação e inclinação
├── ai_analysis.py      # Análise por IA (OpenRouter + fallback local)
├── dashboard.py        # Gráficos Plotly e mapas Folium
├── user_data.py        # Dados pessoais e zonas de FC
├── requirements.txt    # Dependências do projeto
├── .streamlit/
│   └── config.toml     # Configuração de tema escuro
└── README.md           # Este arquivo
```

## 👤 Dados do Usuário

- **Nome:** Marcelo Borges
- **Peso:** 84 kg
- **Altura:** 1,76 m
- **Nascimento:** 01/08/1976 (49 anos)
- **FC Máxima (Tanaka):** ~174 bpm

Os dados ficam em `~/.run_analyzer/user_data.json` e o histórico em `~/.run_analyzer/historico.csv`.

## 🧮 Fórmulas Utilizadas

| Métrica | Fórmula |
|---|---|
| Distância | Haversine (distância entre pontos geográficos) |
| FC Máxima | Tanaka: 208 - 0.7 × idade |
| Zonas de FC | Karvainen: FC reserva × % + FC repouso |
| IMC | peso / altura² |
| Inclinação | (Δelevação / Δdistância) × 100 |

## 🔧 Tecnologias

- **Python 3.13**
- **Streamlit** — Interface web
- **Plotly** — Gráficos interativos
- **Folium** — Mapas (Leaflet.js)
- **Pandas / NumPy** — Processamento de dados
- **gpxpy** — Parse de GPX
- **Pydantic** — Modelagem de dados

## 📝 Licença

Projeto pessoal — uso livre.
