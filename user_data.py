"""
Dados pessoais do usuário para análise de corrida.

Armazena perfil físico, calcula IMC, idade dinâmica,
frequência cardíaca máxima (fórmula de Tanaka) e zonas de treinamento.
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


DATA_DIR = Path.home() / ".run_analyzer"
USER_DATA_FILE = DATA_DIR / "user_data.json"


class ZonaFC(BaseModel):
    """Representa uma zona de frequência cardíaca."""

    nome: str
    minimo: int
    maximo: int
    cor: str = "#888888"

    def __str__(self) -> str:
        return f"{self.nome}: {self.minimo}-{self.maximo} bpm"


class UserData(BaseModel):
    """Perfil completo do usuário corredor."""

    nome: str = "Marcelo Borges"
    iniciais: str = "MB"
    peso_kg: float = Field(default=84.0, ge=20.0, le=300.0)
    altura_m: float = Field(default=1.76, ge=1.0, le=2.5)
    data_nascimento: date = Field(default=date(1976, 8, 1))
    idade_fallback: int = Field(default=49, ge=1, le=150)
    email: str = "marcelosbgs@gmail.com"

    # ── idade dinâmica ──────────────────────────────────────────────

    def get_idade(self) -> int:
        """Calcula idade real a partir da data de nascimento."""
        hoje = date.today()
        idade = hoje.year - self.data_nascimento.year
        if (hoje.month, hoje.day) < (
            self.data_nascimento.month,
            self.data_nascimento.day,
        ):
            idade -= 1
        return idade if idade > 0 else self.idade_fallback

    # ── IMC ─────────────────────────────────────────────────────────

    def imc(self) -> float:
        """Calcula o Índice de Massa Corporal (kg/m²)."""
        return round(self.peso_kg / (self.altura_m**2), 1)

    def classificacao_imc(self) -> str:
        """Classificação OMS do IMC em português."""
        v = self.imc()
        if v < 18.5:
            return "Abaixo do peso"
        if v < 25:
            return "Peso normal"
        if v < 30:
            return "Sobrepeso"
        if v < 35:
            return "Obesidade Grau I"
        if v < 40:
            return "Obesidade Grau II"
        return "Obesidade Grau III"

    # ── Frequência cardíaca máxima (Tanaka) ─────────────────────────

    def fc_maxima(self) -> int:
        """FCM estimada pela fórmula de Tanaka: 208 - 0.7 × idade."""
        return max(100, round(208 - 0.7 * self.get_idade()))

    def fc_repouso(self) -> int:
        """FC de repouso estimada (60-70 bpm para adulto saudável)."""
        return 65

    def zonas_fc(self) -> list[ZonaFC]:
        """Retorna as 5 zonas de treinamento cardíaco."""
        fcm = self.fc_maxima()
        fcr = self.fc_repouso()
        reserva = fcm - fcr

        # Zonas baseadas na FC de reserva (Karvainen)
        zonas = [
            ZonaFC(
                nome="Z1 — Muito Leve",
                minimo=round(fcr + 0.50 * reserva),
                maximo=round(fcr + 0.60 * reserva),
                cor="#22c55e",
            ),
            ZonaFC(
                nome="Z2 — Leve",
                minimo=round(fcr + 0.60 * reserva) + 1,
                maximo=round(fcr + 0.70 * reserva),
                cor="#84cc16",
            ),
            ZonaFC(
                nome="Z3 — Moderado",
                minimo=round(fcr + 0.70 * reserva) + 1,
                maximo=round(fcr + 0.80 * reserva),
                cor="#eab308",
            ),
            ZonaFC(
                nome="Z4 — Intenso",
                minimo=round(fcr + 0.80 * reserva) + 1,
                maximo=round(fcr + 0.90 * reserva),
                cor="#f97316",
            ),
            ZonaFC(
                nome="Z5 — Máximo",
                minimo=round(fcr + 0.90 * reserva) + 1,
                maximo=fcm,
                cor="#ef4444",
            ),
        ]
        return zonas

    def zona_para_fc(self, fc: Optional[float]) -> Optional[ZonaFC]:
        """Retorna a zona correspondente a um valor de FC."""
        if fc is None:
            return None
        fc_int = round(fc)
        for zona in self.zonas_fc():
            if zona.minimo <= fc_int <= zona.maximo:
                return zona
        return None

    # ── persistência ────────────────────────────────────────────────

    def save(self) -> None:
        """Salva os dados do usuário em ~/.run_analyzer/user_data.json."""
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        dados = self.model_dump(mode="json")
        dados["data_nascimento"] = self.data_nascimento.isoformat()
        USER_DATA_FILE.write_text(json.dumps(dados, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls) -> "UserData":
        """Carrega ou cria dados do usuário."""
        if USER_DATA_FILE.exists():
            raw = json.loads(USER_DATA_FILE.read_text())
            if "data_nascimento" in raw:
                raw["data_nascimento"] = date.fromisoformat(raw["data_nascimento"])
            return cls(**raw)
        usuario = cls()
        usuario.save()
        return usuario


# ── Singleton global ────────────────────────────────────────────────

_usuario: Optional[UserData] = None


def get_usuario() -> UserData:
    """Retorna a instância única (singleton) do usuário."""
    global _usuario
    if _usuario is None:
        _usuario = UserData.load()
    return _usuario


def atualizar_usuario(**kwargs) -> UserData:
    """Atualiza campos do usuário e persiste."""
    usuario = get_usuario()
    for chave, valor in kwargs.items():
        if hasattr(usuario, chave):
            setattr(usuario, chave, valor)
    usuario.save()
    return usuario
