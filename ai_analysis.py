"""
Análise dos treinos por Inteligência Artificial.

Envia métricas da corrida para uma LLM via OpenRouter e retorna
uma análise técnica e motivacional em português brasileiro.
Também fornece análises locais via templates como fallback.
"""

from __future__ import annotations

import json
import os
from typing import Optional

import requests


def prepare_run_prompt(metricas: dict, usuario_nome: str = "Marcelo") -> str:
    """
    Monta o prompt para enviar à LLM com os dados da corrida.

    Args:
        metricas: Dicionário com métricas da corrida.
        usuario_nome: Nome do usuário para personalização.

    Returns:
        String do prompt completo.
    """
    dados = {
        "distancia_km": metricas.get("distancia_km"),
        "duracao": metricas.get("duracao_str"),
        "pace_medio": metricas.get("pace_medio"),
        "velocidade_media_kmh": metricas.get("velocidade_media_kmh"),
        "fc_media": metricas.get("fc_media"),
        "fc_max": metricas.get("fc_max"),
        "ganho_elevacao_m": metricas.get("ganho_elevacao_m"),
        "tempo_parado": metricas.get("tempo_parado_str"),
        "numero_paradas": metricas.get("numero_paradas"),
    }

    prompt = f"""Você é um coach de corrida experiente e motivador. Analise este treino do {usuario_nome} em português brasileiro:

===== DADOS DO TREINO =====
Distância: {dados['distancia_km']} km
Duração: {dados['duracao']}
Pace médio: {dados['pace_medio']} min/km
Velocidade média: {dados['velocidade_media_kmh']} km/h
Frequência cardíaca média: {dados['fc_media']} bpm
Frequência cardíaca máxima: {dados['fc_max']} bpm
Ganho de elevação: {dados['ganho_elevacao_m']} m
Tempo parado: {dados['tempo_parado']}
Paradas: {dados['numero_paradas']}

===== INSTRUÇÕES =====
Forneça uma análise em 3 a 5 frases que seja:
1. Técnica — comente sobre ritmo, esforço, desempenho
2. Motivacional — incentive o progresso
3. Personalizada — use os dados acima como base

Responda APENAS com a análise, sem saudações ou introduções.
Use tom de coach, encorajador mas honesto.
Não use emojis."""
    return prompt


def analyze_with_openrouter(
    metricas: dict,
    api_key: str,
    usuario_nome: str = "Marcelo",
    model: str = "openai/gpt-4o-mini",
) -> str:
    """
    Envia os dados da corrida para OpenRouter e retorna a análise.

    Args:
        metricas: Dicionário com métricas da corrida.
        api_key: Chave de API do OpenRouter.
        usuario_nome: Nome do usuário.
        model: Modelo da LLM (padrão: gpt-4o-mini, mais econômico).

    Returns:
        Análise em texto, ou mensagem de erro se a API falhar.
    """
    prompt = prepare_run_prompt(metricas, usuario_nome)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Você é um coach de corrida experiente. Responda apenas com a análise, sem introduções.",
            },
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 300,
        "temperature": 0.7,
    }

    try:
        resp = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=headers,
            json=payload,
            timeout=30,
        )
        resp.raise_for_status()
        dados = resp.json()
        choices = dados.get("choices", [])
        if choices:
            return str(choices[0]["message"]["content"]).strip()
        return "❌ Resposta vazia da API."
    except requests.exceptions.Timeout:
        return "⏱️ A API demorou muito para responder. Tente novamente."
    except requests.exceptions.RequestException as e:
        return f"⚠️ Erro ao conectar com a API: {e}"
    except (json.JSONDecodeError, KeyError, IndexError) as e:
        return f"⚠️ Erro ao processar resposta: {e}"


def analyze_local(metricas: dict, usuario_nome: str = "Marcelo") -> str:
    """
    Gera uma análise local baseada em templates, sem depender de API externa.

    Args:
        metricas: Dicionário com métricas da corrida.
        usuario_nome: Nome do usuário.

    Returns:
        Análise textual.
    """
    dist = metricas.get("distancia_km", 0)
    pace = metricas.get("pace_medio", "—")
    fc = metricas.get("fc_media")
    elev = metricas.get("ganho_elevacao_m", 0)
    paradas = metricas.get("numero_paradas", 0)

    partes: list[str] = []

    # Avaliação da distância
    if dist < 2:
        partes.append(f"{usuario_nome}, bom treino de {dist:.1f} km! "
                       "Corridas curtas são fundamentais para manter a consistência.")
    elif dist < 5:
        partes.append(f"Ótimo percurso de {dist:.1f} km! "
                       "Você está construindo uma boa base aeróbica.")
    elif dist < 10:
        partes.append(f"Excelente volume de {dist:.1f} km! "
                       "Sua resistência está evoluindo muito bem.")
    else:
        partes.append(f"Distância expressiva de {dist:.1f} km! "
                       "Parabéns pela resistência e disciplina.")

    # Pace
    if pace and pace != "—":
        try:
            m, s = pace.split(":")
            pace_min = int(m) * 60 + int(s)
            if pace_min < 330:
                partes.append("O pace está muito rápido — excelente condicionamento!")
            elif pace_min < 420:
                partes.append("Ritmo forte e consistente. Continue assim!")
            elif pace_min < 540:
                partes.append("Bom ritmo de trote. Mantenha essa constância.")
            elif pace_min < 700:
                partes.append("Ritmo confortável, ideal para treinos regenerativos.")
            else:
                partes.append("Ritmo leve, ótimo para caminhada ou recuperação ativa.")
        except (ValueError, IndexError):
            pass

    # Frequência cardíaca
    if fc is not None:
        if fc < 120:
            partes.append(f"FC média de {fc:.0f} bpm — esforço muito leve, ótimo para aquecimento.")
        elif fc < 140:
            partes.append(f"FC média de {fc:.0f} bpm — zona aeróbica leve, ideal para queima de gordura.")
        elif fc < 160:
            partes.append(f"FC média de {fc:.0f} bpm — zona de treino moderado, bom condicionamento.")
        else:
            partes.append(f"FC média de {fc:.0f} bpm — esforço intenso, ótimo treino de performance.")

    # Elevação
    if elev > 50:
        partes.append(f"Com {elev:.0f}m de ganho acumulado, você trabalhou bem a musculatura das pernas e o sistema cardiovascular em subidas.")
    elif elev > 20:
        partes.append(f"Leve ondulação no percurso ({elev:.0f}m de ganho), bom para variar o estímulo.")
    elif elev > 0:
        partes.append("Percurso predominantemente plano, ideal para trabalhar ritmo constante.")

    # Paradas
    if paradas == 0:
        partes.append("Você manteve o movimento contínuo sem paradas — excelente resistência!")
    elif paradas == 1:
        partes.append("Apenas uma parada ao longo do percurso, bom controle de ritmo.")
    elif paradas <= 3:
        partes.append(f"{paradas} paradas durante o treino — tente reduzir gradualmente para melhorar o condicionamento.")
    else:
        partes.append(f"Registradas {paradas} paradas. Que tal tentar diminuir as pausas no próximo treino?")

    return " ".join(partes)


def analyze_run(
    metricas: dict,
    usuario_nome: str = "Marcelo",
    api_key: Optional[str] = None,
    model: str = "openai/gpt-4o-mini",
) -> str:
    """
    Função principal: tenta usar OpenRouter, cai para análise local se
    não tiver API key ou se houver falha.

    Args:
        metricas: Dicionário com métricas da corrida.
        usuario_nome: Nome do usuário.
        api_key: Chave OpenRouter (opcional).
        model: Modelo da LLM.

    Returns:
        Análise em texto.
    """
    if api_key:
        resultado = analyze_with_openrouter(metricas, api_key, usuario_nome, model)
        # Se a API retornou erro, usa fallback local
        if not resultado.startswith("❌") and not resultado.startswith("⏱️") and not resultado.startswith("⚠️"):
            return resultado

    return analyze_local(metricas, usuario_nome)
