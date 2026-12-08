"""Gera transações com mensagem do cliente em texto livre e golpes de engenharia social.

Parte do mesmo gerador do experimento 1 e acrescenta:
  - `mensagem_cliente`: o que o cliente escreveu no chat do app nas 24h antes da
    transação (vazio quando não escreveu nada)
  - padrão `golpe_engenharia_social`: o próprio cliente faz um Pix porque foi enganado
    (falso funcionário do banco, falso parente, prêmio, investimento milagroso...).
    Dispositivo, local e horário são os de sempre.

Só uma parte das vítimas (`--golpes-com-mensagem`, padrão 30%) conta a história do golpe no
chat antes do Pix: na vida real a maioria não avisa o banco. As outras às vezes mandam uma
mensagem comum, como qualquer cliente.

Há também mensagens legítimas com as mesmas palavras ("ligação do banco", "filho",
"investimento", "sorteio"), para que procurar palavras-chave não resolva sozinho.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from gerar_dados import gerar

# --- golpes: frases montadas em pedaços, para ter variedade ---
GOLPE_HISTORIAS = [
    "recebi uma ligação da central de segurança do banco dizendo que minha conta foi invadida e que eu "
    "preciso transferir o saldo para uma conta segura",
    "um atendente do banco falou comigo no whatsapp e pediu um pix de teste pra liberar meu cartão",
    "meu filho trocou de número e me pediu um pix urgente pra pagar um boleto que venceu hoje",
    "minha mãe mandou mensagem de um número novo pedindo dinheiro emprestado, disse que o celular quebrou",
    "ganhei um sorteio de uma loja e preciso pagar a taxa de liberação do prêmio antes de receber",
    "achei um carro muito barato num leilão online e o vendedor pediu o sinal por pix para segurar o preço",
    "entrei num grupo de investimento que rende 3% ao dia e o gerente pediu um aporte para liberar meus lucros",
    "a moça do suporte disse que meu cpf vai ser bloqueado se eu não pagar a regularização ainda hoje",
    "uma empresa me ofereceu emprego de avaliar produtos em casa mas preciso pagar o cadastro primeiro",
    "um técnico do banco me ligou falando que tem uma compra suspeita e me orientou a fazer uma transferência "
    "para estornar",
]
GOLPE_URGENCIA = [
    "", " ele disse que tem que ser agora", " pediram pra eu não comentar com ninguém",
    " falaram que se eu desligar perco tudo", " é urgente, por favor libera", " disseram que é procedimento normal",
]
GOLPE_PERGUNTA = [
    "", " como aumento meu limite do pix?", " o pix não está passando, o que faço?",
    " por que meu limite noturno está baixo?", " preciso fazer hoje ainda",
]

# --- mensagens legítimas, incluindo as "pegadinhas" com palavras parecidas ---
LEGITIMAS = [
    "quero aumentar meu limite do pix para pagar o aluguel do mês",
    "vou transferir uma mesada pro meu filho que está estudando em outra cidade",
    "como faço para pagar um boleto pelo aplicativo?",
    "recebi uma ligação dizendo ser do banco pedindo meus dados, desliguei e bloqueei o número",
    "meu filho trocou de número, como atualizo o contato dele no app?",
    "paguei o sinal do carro na concessionária, vocês conseguem confirmar se o pix caiu?",
    "vou viajar semana que vem, por favor não bloqueiem meu cartão",
    "fiz um investimento no tesouro direto pela corretora e quero saber o prazo de resgate",
    "esqueci minha senha do aplicativo",
    "o cartão não passou no mercado, está com algum problema?",
    "ganhei um sorteio no meu aniversário da empresa e quero saber se preciso declarar",
    "quero cancelar uma assinatura de streaming que não uso mais",
    "como faço pra pedir a segunda via do cartão?",
    "minha mãe pediu pra eu pagar a conta de luz dela, posso usar o pix?",
    "vou pagar o pedreiro da reforma hoje, o valor é maior que o normal",
    "recebi um sms estranho com link de premiação, ignorei, só avisando vocês",
    "qual a taxa do parcelamento da fatura?",
    "quero aumentar o limite do cartão",
    "vou comprar um notebook à vista, o limite aguenta?",
    "o atendente da loja disse que o pagamento não foi aprovado, podem verificar?",
]


def _mensagem_golpe(rng: np.random.Generator, historia: int) -> str:
    texto = GOLPE_HISTORIAS[historia] + "." + rng.choice(GOLPE_URGENCIA) + rng.choice(GOLPE_PERGUNTA)
    if rng.random() < 0.3:
        texto = texto.replace("pix", "PIX").replace("você", "vc")
    return texto.strip()


def gerar_com_texto(n: int, taxa_fraude: float, taxa_golpe: float, seed: int,
                    golpes_com_mensagem: float = 0.3) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1000)
    df = gerar(n, taxa_fraude, seed)
    df["transacao_id"] = "X" + df["transacao_id"].str[1:]  # ids próprios: não mistura com o cache do exp. 1

    # Pix legítimos grandes (aluguel, reforma...), que se parecem com o valor de um golpe.
    legit = df.index[df.fraude == 0]
    grandes = rng.choice(legit, size=int(0.03 * n), replace=False)
    df.loc[grandes, "categoria"] = "transferencia_pix"
    df.loc[grandes, "comerciante"] = "Pix para terceiro"
    df.loc[grandes, "canal"] = "online"
    df.loc[grandes, "distancia_ultima_compra_km"] = 0.0
    df.loc[grandes, "valor"] = (df.loc[grandes, "media_cliente_30d"] * rng.uniform(2, 10, len(grandes))).round(2)

    # Golpes: Pix feito pelo próprio cliente, no aparelho e horário de sempre.
    candidatos = np.setdiff1d(legit, grandes)
    golpes = rng.choice(candidatos, size=int(taxa_golpe * n), replace=False)
    sutil = rng.random(len(golpes)) < 0.4
    df.loc[golpes, "fraude"] = 1
    df.loc[golpes, "padrao_fraude"] = "golpe_engenharia_social"
    df.loc[golpes, "categoria"] = "transferencia_pix"
    df.loc[golpes, "comerciante"] = "Pix para terceiro"
    df.loc[golpes, "canal"] = "online"
    df.loc[golpes, "distancia_ultima_compra_km"] = 0.0
    df.loc[golpes, "dispositivo_novo"] = False
    df.loc[golpes, "senha_errada_24h"] = 0
    df.loc[golpes, "tentativas_ultima_hora"] = rng.integers(0, 2, len(golpes))
    df.loc[golpes, "valor"] = (df.loc[golpes, "media_cliente_30d"]
                               * np.where(sutil, rng.uniform(1.5, 3, len(golpes)), rng.uniform(3, 12, len(golpes)))
                               ).round(2)

    # Mensagens: 35% de todos os clientes escrevem algo comum; parte das vítimas conta o golpe.
    # dtype=object é essencial: um array de texto do numpy tem tamanho fixo e cortaria em silêncio
    # as mensagens de golpe mais longas que a maior mensagem legítima.
    msg = np.where(rng.random(n) < 0.35, rng.choice(LEGITIMAS, n), "").astype(object)
    # `historia_golpe` diz qual roteiro o golpista usou (-1 = não é golpe). Serve para o experimento
    # esconder alguns roteiros do treino; nunca é enviada a nenhum modelo.
    historia = np.full(n, -1)
    for i in golpes:
        pos = df.index.get_loc(i)
        historia[pos] = rng.integers(0, len(GOLPE_HISTORIAS))
        if rng.random() < golpes_com_mensagem:
            msg[pos] = _mensagem_golpe(rng, historia[pos])
    df["mensagem_cliente"] = msg
    df["historia_golpe"] = historia
    df["razao_valor_media"] = (df["valor"] / df["media_cliente_30d"]).round(2)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--taxa-fraude", type=float, default=0.018, help="fraudes dos 3 padrões do experimento 1")
    ap.add_argument("--taxa-golpe", type=float, default=0.012, help="golpes de engenharia social")
    ap.add_argument("--golpes-com-mensagem", type=float, default=0.3,
                    help="fração das vítimas de golpe que contam a história no chat")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", type=Path, default=Path("dados/transacoes_texto.csv"))
    args = ap.parse_args()

    df = gerar_com_texto(args.n, args.taxa_fraude, args.taxa_golpe, args.seed, args.golpes_com_mensagem)
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.saida, index=False)
    print(f"{len(df)} transações salvas em {args.saida} | fraudes: {df.fraude.sum()} ({df.fraude.mean():.2%})")
    print(df.padrao_fraude.value_counts().to_string())
    print(f"com mensagem: {(df.mensagem_cliente != '').mean():.1%}")


if __name__ == "__main__":
    main()
