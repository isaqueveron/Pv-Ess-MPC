"""
Otimizacao do ganho lambda (PESO_LAMBDA) do MPC economico.

Estrategia (robusta a ruido do solver, sem depender de gradiente):
  1) Varredura grossa em escala logaritmica.
  2) Refinamento em torno do melhor ponto (vizinhos +-1 decada, escala log).
Cada teste simula 72 h (3 dias) em malha fechada e mede o custo liquido (R$).
Menor custo liquido = melhor (negativo = lucro).

O grafico final marca:
  - o joelho da curva (onde o custo comeca a subir);
  - o lambda em que o custo liquido cruza zero (lucro -> prejuizo).

Coloque este arquivo na mesma pasta do script principal, do modelo da planta
e do mpc_economico_microrrede_qp.py.
"""
import io
import csv
import contextlib
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from modelo_microrrede_pv_ess import (
    PainelFotovoltaicoVirtual,
    BateriaVirtual,
    MicrorredeVirtual,
)
from mpc_economico_microrrede_qp import MPC_Economico

# ----------------------------------------------------------------- #
# CONFIGURACAO
# ----------------------------------------------------------------- #
CASO            = "C2"            # "C2" (incerteza/descasamento) ou "C1" (perfeito)
N_HORAS_TESTE   = 72              # 3 dias por teste
INICIOS_JANELA  = [0]             # horas de inicio das janelas; ex.: [0, 72] media 2 janelas
LAMBDA_MIN_EXP  = -12             # varredura grossa: 10^-12 ...
LAMBDA_MAX_EXP  = -6              # ... ate 10^-6
PASSOS_GROSSA   = 13              # pontos da varredura grossa
PASSOS_REFINO   = 9               # pontos do refinamento
LAMBDA_REFERENCIA = 1e-9          # valor atual, incluido na comparacao

H_PRED, H_CTRL  = 24, 12
PESO_SOC        = 1e7
SOC_MIN_MPC, SOC_MAX_MPC = 0.1, 0.9

PLANTA_PV, PLANTA_CAP, PLANTA_PCS, PLANTA_EFF = 2000e3, 4000e3, 1000e3, 0.90

ARQ_AL4 = "Potência Ativa-data-2026-09-17 15_31_43_al4_dia15_09_26.csv"
ARQ_RU  = "Potência Ativa-data-2026-09-17 15_32_17_RU_dia15_09_26.csv"


# ----------------------------------------------------------------- #
# DADOS (mesma realizacao seed 42 do script principal)
# ----------------------------------------------------------------- #
def ler_e_limpar_csv(caminho):
    dados = {}
    with open(caminho, mode="r", encoding="utf-8") as f:
        for linha in csv.DictReader(f):
            dt = datetime.strptime(linha["Time"], "%Y-%m-%d %H:%M:%S")
            chave = dt.replace(minute=0, second=0)
            valor = float(linha["Potência ativa"].replace(" kW", "").replace(",", "."))
            d = dados.setdefault(chave, {"soma": 0.0, "n": 0})
            d["soma"] += valor
            d["n"] += 1
    return {h: dados[h]["soma"] / dados[h]["n"] for h in sorted(dados)}


def carregar_perfil_carga_168h():
    al4, ru = ler_e_limpar_csv(ARQ_AL4), ler_e_limpar_csv(ARQ_RU)
    c48 = [(al4[h] + ru[h]) * 1000.0 for h in sorted(al4) if h in ru]
    return np.tile(c48, int(np.ceil(168 / len(c48))))[:168]


def obter_previsao_tarifa(hora_atual, horizonte):
    hh = (hora_atual + np.arange(horizonte)) % 24
    buy = np.full(horizonte, 3.0)
    sell = np.where((hh >= 18) & (hh <= 21), 1.98, 0.58)
    return buy, sell


def obter_previsao_ciclica(perfil, hora_atual, horizonte):
    return perfil[(hora_atual + np.arange(horizonte)) % len(perfil)]


def gerar_dados(seed=42, n=168):
    np.random.seed(seed)
    horas = np.arange(n)
    carga_pred = carregar_perfil_carga_168h()
    carga_real = np.clip(
        carga_pred + np.random.normal(0, np.max(carga_pred) * 0.10, n), 0, None)

    dias = horas // 24
    base_dia = np.clip(900 * np.random.normal(1.0, 0.4, dias[-1] + 1), 200, 1100)
    base = base_dia[dias]
    irr_pred = np.clip(base * np.sin(np.pi * (horas - 6) / 12), 0, None)
    desvio = np.where(base < 600, 0.15, 0.10)
    irr_real = np.clip(irr_pred * np.random.normal(1.0, desvio), 0, None)
    irr_real[irr_pred == 0] = 0

    buy_real, sell_real = obter_previsao_tarifa(0, n)
    return dict(irr_pred=irr_pred, irr_real=irr_real, carga_pred=carga_pred,
                carga_real=carga_real, buy=buy_real, sell=sell_real)


# ----------------------------------------------------------------- #
# SIMULACAO DE UM TESTE
# ----------------------------------------------------------------- #
def simular(lam, dados, inicio, caso=CASO, n_horas=N_HORAS_TESTE):
    """Roda n_horas em malha fechada. Retorna (custo_liquido_R$, falhas_solver)."""
    painel = PainelFotovoltaicoVirtual(potencia_nominal_w=PLANTA_PV)
    bateria = BateriaVirtual(
        capacidade_maxima_wh=PLANTA_CAP, eficiencia_carga=PLANTA_EFF,
        eficiencia_descarga=PLANTA_EFF,
        potencia_maxima_carga_w=PLANTA_PCS, potencia_maxima_descarga_w=PLANTA_PCS,
        soc_minimo=0.0, soc_maximo=1.0, soc_inicial=0.48,
        passo_tempo_segundos=3600.0)
    micro = MicrorredeVirtual(painel, bateria, passo_tempo_segundos=3600.0)

    if caso == "C1":
        params = dict(capacidade_maxima_bateria_wh=PLANTA_CAP,
                      eficiencia_carga=PLANTA_EFF, eficiencia_descarga=PLANTA_EFF,
                      potencia_nominal_pv_w=PLANTA_PV,
                      potencia_bateria_min_w=-PLANTA_PCS,
                      potencia_bateria_max_w=PLANTA_PCS)
        irr_ctrl, carga_ctrl = dados["irr_real"], dados["carga_real"]
    else:
        params = dict(capacidade_maxima_bateria_wh=4500e3,
                      eficiencia_carga=0.86, eficiencia_descarga=0.98,
                      potencia_nominal_pv_w=2200e3,
                      potencia_bateria_min_w=-PLANTA_PCS,
                      potencia_bateria_max_w=PLANTA_PCS)
        irr_ctrl, carga_ctrl = dados["irr_pred"], dados["carga_pred"]

    ctrl = MPC_Economico(
        horizonte_predicao=H_PRED, horizonte_controle=H_CTRL,
        peso_lambda=lam, delta_potencia_bateria_max_w=PLANTA_PCS,
        irradiancia_referencia_w_m2=1000.0, passo_tempo_segundos=3600.0,
        soc_minimo=SOC_MIN_MPC, soc_maximo=SOC_MAX_MPC,
        peso_penalidade_soc=PESO_SOC, **params)

    custo, pot_ant, falhas = 0.0, 0.0, 0
    for h in range(inicio, inicio + n_horas):
        ih = obter_previsao_ciclica(irr_ctrl, h, H_PRED)
        lh = obter_previsao_ciclica(carga_ctrl, h, H_PRED)
        b, s = obter_previsao_tarifa(h, H_PRED)

        # calcular_u imprime o status do OSQP a cada chamada: captura e conta falhas
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            pref = ctrl.calcular_u(bateria.get_soc(), pot_ant, ih, lh, b, s)
        falhas += sum(1 for ln in buf.getvalue().splitlines()
                      if ln.strip() and not ln.strip().startswith("solved"))

        res = micro.executar_passo_simulacao(
            dados["irr_real"][h], dados["carga_real"][h], pref,
            dados["buy"][h], dados["sell"][h])
        pot_ant = res["potencia_bateria_w"]

        p_kw = res["potencia_rede_w"] / 1000.0
        custo += p_kw * (dados["buy"][h] if p_kw > 0 else dados["sell"][h])
    return custo, falhas


def avaliar(lam, dados):
    """Media sobre as janelas definidas em INICIOS_JANELA."""
    custos, falhas = zip(*(simular(lam, dados, i) for i in INICIOS_JANELA))
    return float(np.mean(custos)), int(np.sum(falhas))


# ----------------------------------------------------------------- #
# BUSCA
# ----------------------------------------------------------------- #
def varredura(lambdas, dados, cache, rotulo):
    print(f"\n--- {rotulo} ---")
    print(f"{'lambda':>12} {'custo liq. (R$)':>16} {'falhas solver':>14}")
    for lam in lambdas:
        chave = float(f"{lam:.6e}")
        if chave not in cache:
            cache[chave] = avaliar(lam, dados)
        c, f = cache[chave]
        print(f"{lam:12.3e} {c:16.2f} {f:14d}")


# ----------------------------------------------------------------- #
# ANALISE DA CURVA
# ----------------------------------------------------------------- #
def cruzamento_zero(lams, custos):
    """lambda (interpolado em escala log) onde o custo passa de negativo para positivo."""
    x = np.log10(lams)
    for i in range(len(custos) - 1):
        if custos[i] < 0 <= custos[i + 1]:
            t = -custos[i] / (custos[i + 1] - custos[i])
            return 10 ** (x[i] + t * (x[i + 1] - x[i]))
    return None


def joelho(lams, custos):
    """Joelho da curva: ponto de maior distancia ate a corda que liga o primeiro
    e o ultimo ponto (metodo tipo Kneedle, com eixos normalizados e lambda em log)."""
    x = np.log10(lams)
    y = np.asarray(custos, dtype=float)
    xn = (x - x.min()) / (x.max() - x.min())
    yn = (y - y.min()) / (y.max() - y.min())
    corda = yn[0] + (yn[-1] - yn[0]) * xn
    return lams[np.argmax(corda - yn)]


# ----------------------------------------------------------------- #
# EXECUCAO PRINCIPAL
# ----------------------------------------------------------------- #
if __name__ == "__main__":
    dados = gerar_dados()
    cache = {}

    # 1) varredura grossa (+ valor de referencia atual)
    grossa = np.logspace(LAMBDA_MIN_EXP, LAMBDA_MAX_EXP, PASSOS_GROSSA)
    grossa = np.unique(np.append(grossa, LAMBDA_REFERENCIA))
    varredura(grossa, dados, cache, f"Varredura grossa ({CASO}, {N_HORAS_TESTE} h)")

    melhor = min(cache, key=lambda k: cache[k][0])

    # 2) refinamento: +-1 decada em torno do melhor
    fino = np.logspace(np.log10(melhor) - 1, np.log10(melhor) + 1, PASSOS_REFINO)
    varredura(fino, dados, cache, "Refinamento")

    melhor = min(cache, key=lambda k: cache[k][0])
    c_ref = cache.get(float(f"{LAMBDA_REFERENCIA:.6e}"), (np.nan, 0))[0]

    ordem = np.array(sorted(cache))
    custos = np.array([cache[k][0] for k in ordem])
    lam_zero = cruzamento_zero(ordem, custos)
    lam_joelho = joelho(ordem, custos)

    print("\n" + "=" * 60)
    print(f"Melhor lambda      : {melhor:.3e}")
    print(f"Custo liquido      : {cache[melhor][0]:.2f} R$ (negativo = lucro)")
    print(f"Falhas do solver   : {cache[melhor][1]}")
    print(f"Lambda de referencia {LAMBDA_REFERENCIA:.1e}: {c_ref:.2f} R$")
    print(f"Ganho vs referencia: {c_ref - cache[melhor][0]:.2f} R$")
    print(f"Joelho da curva    : {lam_joelho:.3e}")
    print(f"Custo = 0 em       : {lam_zero:.3e}" if lam_zero else "Custo nao cruza zero")
    print("=" * 60)

    # salva CSV e grafico
    with open("resultado_lambda.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lambda", "custo_liquido_reais", "falhas_solver"])
        for k in ordem:
            w.writerow([k, cache[k][0], cache[k][1]])

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.semilogx(ordem, custos, "o-", ms=4)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.axvline(lam_joelho, color="tab:orange", ls="--",
               label=f"joelho = {lam_joelho:.2e}")
    if lam_zero:
        ax.axvline(lam_zero, color="tab:red", ls=":",
                   label=f"custo = 0 em {lam_zero:.2e}")
    ax.set_xlabel("$\\lambda$ (PESO_LAMBDA)")
    ax.set_ylabel(f"Custo liquido em {N_HORAS_TESTE} h (R$)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("resultado_lambda.png", dpi=200)
    print("Gerados: resultado_lambda.csv e resultado_lambda.png")