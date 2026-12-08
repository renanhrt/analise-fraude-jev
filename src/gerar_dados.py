"""Gera um dataset sintético de transações de cartão de crédito com padrões de fraude.

Os dados são inventados, então podem ser enviados à API do Jev sem expor ninguém
(LGPD). Depois dá para trocar por um dataset público (IEEE-CIS, PaySim) mantendo
as mesmas colunas usadas pelos outros scripts.

Padrões de fraude simulados:
  - teste_de_cartao: muitas tentativas de valor baixo em pouco tempo, online
  - cartao_clonado: compra presencial longe do estado do cliente, pouco tempo
    depois da última compra (deslocamento impossível)
  - conta_tomada: dispositivo novo, online, valor muito acima da média, madrugada
Também há transações legítimas "estranhas" (viagem, compra grande) e fraudes
sutis, para o problema não ficar trivial.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ESTADOS = ["RS", "SC", "PR", "SP", "RJ", "MG", "BA", "PE", "CE", "DF", "GO", "AM"]
CATEGORIAS = ["supermercado", "restaurante", "combustivel", "farmacia", "vestuario",
              "eletronicos", "viagem", "streaming", "joalheria", "jogos_online", "transferencia_pix"]
CANAIS = ["presencial", "online", "aproximacao"]

COMERCIANTES = {
    "supermercado": ["Mercado Bom Preço", "Super Rissul", "Atacadão Central"],
    "restaurante": ["Restaurante Sabor Gaúcho", "Pizzaria Napoli", "Lanchonete do Zé"],
    "combustivel": ["Posto Ipiranga BR-116", "Posto Shell Centro"],
    "farmacia": ["Farmácia Panvel", "Drogaria São João"],
    "vestuario": ["Loja Renner", "C&A Shopping"],
    "eletronicos": ["Kabum Online", "Magazine Eletro", "TechStore Importados"],
    "viagem": ["Companhia Aérea Azul", "Hotel Beira Mar", "Booking Reservas"],
    "streaming": ["Netflix", "Spotify"],
    "joalheria": ["Joalheria Ouro Fino", "Vivara"],
    "jogos_online": ["Steam Wallet", "GiftCards Express", "Créditos Game Store"],
    "transferencia_pix": ["Pix para terceiro", "Pix recarga carteira digital"],
}


def gerar(n: int, taxa_fraude: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_clientes = max(200, n // 25)

    clientes = pd.DataFrame({
        "cliente_id": np.arange(n_clientes),
        "estado_cliente": rng.choice(ESTADOS, n_clientes, p=[.2, .1, .1, .2, .1, .08, .05, .05, .04, .03, .03, .02]),
        "media_30d": np.round(rng.lognormal(mean=4.6, sigma=0.6, size=n_clientes), 2),  # ~R$ 100
        "idade_conta_dias": rng.integers(30, 4000, n_clientes),
    })

    linhas = []
    for i in range(n):
        c = clientes.iloc[rng.integers(0, n_clientes)]
        fraude = rng.random() < taxa_fraude
        padrao = "nenhum"

        # --- transação legítima base ---
        categoria = rng.choice(CATEGORIAS, p=[.22, .18, .13, .09, .09, .08, .04, .07, .02, .04, .04])
        canal = rng.choice(CANAIS, p=[.45, .3, .25])
        valor = max(1.0, rng.lognormal(np.log(c.media_30d), 0.7))
        hora = int(np.clip(rng.normal(15, 4), 6, 23))
        estado_tx = c.estado_cliente
        dispositivo_novo = rng.random() < 0.08
        tentativas_1h = int(rng.poisson(0.6))
        minutos_desde_ultima = float(rng.exponential(600))
        distancia_km = float(rng.exponential(8))
        senha_errada_24h = int(rng.random() < 0.06)
        if canal != "online" and rng.random() < 0.05:
            hora = int(rng.integers(0, 6))  # gente que compra de madrugada

        # legítimos incomuns (ruído): viagem e compras grandes
        if not fraude and rng.random() < 0.05:
            estado_tx = rng.choice(ESTADOS)
            distancia_km = float(rng.uniform(300, 3000))
            minutos_desde_ultima = float(rng.uniform(240, 2000))  # tempo de voo plausível
            categoria = rng.choice(["viagem", "restaurante", "combustivel"])
        if not fraude and rng.random() < 0.03:
            valor *= rng.uniform(4, 10)
            categoria = rng.choice(["eletronicos", "joalheria", "viagem"])

        if fraude:
            padrao = rng.choice(["teste_de_cartao", "cartao_clonado", "conta_tomada"], p=[.3, .35, .35])
            sutil = rng.random() < 0.45  # fraudes que imitam o cliente
            if padrao == "teste_de_cartao":
                canal = "online"
                categoria = rng.choice(["jogos_online", "streaming", "transferencia_pix"])
                valor = float(rng.uniform(1, 15))
                tentativas_1h = int(rng.integers(1, 4) if sutil else rng.integers(4, 20))
                minutos_desde_ultima = float(rng.uniform(0.5, 10) if not sutil else rng.exponential(120))
                if sutil:
                    valor = float(rng.uniform(5, 60))
                hora = int(rng.integers(0, 24))
            elif padrao == "cartao_clonado":
                canal = "presencial"
                estado_tx = rng.choice([e for e in ESTADOS if e != c.estado_cliente])
                distancia_km = float(rng.uniform(400, 3500)) if not sutil else float(rng.uniform(30, 600))
                if sutil and rng.random() < 0.5:
                    estado_tx = c.estado_cliente  # clonado e usado na mesma região
                minutos_desde_ultima = float(rng.uniform(5, 90)) if not sutil else float(rng.uniform(120, 400))
                categoria = rng.choice(["eletronicos", "joalheria", "combustivel", "vestuario"])
                valor = c.media_30d * float(rng.uniform(2, 15) if not sutil else rng.uniform(1, 3))
            else:  # conta_tomada
                canal = "online"
                dispositivo_novo = True if not sutil else rng.random() < 0.5
                categoria = rng.choice(["eletronicos", "transferencia_pix", "joalheria", "jogos_online"])
                valor = c.media_30d * float(rng.uniform(5, 30) if not sutil else rng.uniform(1.5, 4))
                hora = int(rng.integers(0, 6)) if not sutil else int(rng.integers(8, 22))
                senha_errada_24h = int(rng.integers(1, 6)) if not sutil else int(rng.random() < 0.3)

        if fraude and rng.random() < 0.03:
            fraude = False  # fraude não reportada: ruído de rótulo, como na vida real
            padrao = "nenhum"

        if canal == "online":
            distancia_km = 0.0  # sem localização física

        linhas.append({
            "transacao_id": f"T{i:06d}",
            "cliente_id": int(c.cliente_id),
            "valor": round(float(valor), 2),
            "media_cliente_30d": float(c.media_30d),
            "razao_valor_media": round(float(valor) / float(c.media_30d), 2),
            "hora": hora,
            "categoria": categoria,
            "comerciante": rng.choice(COMERCIANTES[categoria]),
            "canal": canal,
            "estado_cliente": c.estado_cliente,
            "estado_transacao": estado_tx,
            "distancia_ultima_compra_km": round(distancia_km, 1),
            "minutos_desde_ultima_compra": round(minutos_desde_ultima, 1),
            "tentativas_ultima_hora": tentativas_1h,
            "dispositivo_novo": bool(dispositivo_novo),
            "senha_errada_24h": senha_errada_24h,
            "idade_conta_dias": int(c.idade_conta_dias),
            "fraude": int(fraude),
            "padrao_fraude": padrao,
        })

    return pd.DataFrame(linhas)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=30_000, help="número de transações")
    ap.add_argument("--taxa-fraude", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", type=Path, default=Path("dados/transacoes.csv"))
    args = ap.parse_args()

    df = gerar(args.n, args.taxa_fraude, args.seed)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.saida, index=False)
    print(f"{len(df)} transações salvas em {args.saida} | fraudes: {df.fraude.sum()} ({df.fraude.mean():.2%})")
    print(df.padrao_fraude.value_counts().to_string())


if __name__ == "__main__":
    main()
