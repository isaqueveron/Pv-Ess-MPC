# Incremental Economic MPC – Microrrede PV-BESS

Simulação em malha fechada de 7 dias (168 h, passo de 1 h, `seed = 42`) de uma microrrede conectada à rede com PV + BESS, com **planta separada do modelo do controlador**.

## Experimentos

- **C0 – No BESS:** bateria desligada (`Pb = 0`). Referência de custo e de troca com a rede.
- **C1 – Perfect/matched MPC:** MPC recebe carga e irradiância reais e usa os mesmos parâmetros da planta (`PV = 2000 kW`, `Capacidade = 4000 kWh`, `ηc = ηd = 90 %`). Benchmark ideal.
- **C2 – Uncertain/mismatched MPC:** MPC recebe previsões com erro e usa parâmetros diferentes da planta (`PV = 2200 kW`, `Capacidade = 4500 kWh`, `ηc = 86 %`, `ηd = 98 %`). Caso principal.
- **C3 – Rule-based (classic BESS):** controle heurístico baseado em regras — descarrega na potência máxima (`1000 kW`) no horário de ponta (18h–21h), carrega absorvendo o excedente fotovoltaico (`PV − Carga`) fora da ponta e permanece ocioso caso contrário.

**Configuração comum**
- **Planta real (BESS C&I de 4 h):** PV nominal de `2000 kW`, bateria de `4000 kWh` / `1000 kW`, eficiências de carga e descarga de `90 %` e `SOC inicial = 48 %`
- **Controlador MPC:** horizonte de predição `Np = 24 h` e de controle `Nu = 24 h`, formulação por Programação Quadrática (QP) sobre os incrementos de potência da bateria (`λ = 1e-9`, penalidade soft de SOC `1e6` fora da faixa `10 % – 90 %`)
- **Tarifas:**
  - Compra: `R$ 3,00/kWh`
  - Venda: `R$ 1,98/kWh` (18h–21h) e `R$ 0,58/kWh` nas demais horas
- As quatro simulações usam a mesma realização estocástica

**Convenção de sinais:** bateria positiva = descarga; rede positiva = importação.

---

## Figuras

### Fig. 2 – Net load previsto x realizado
![Net load](fig_net_load_forecast_v2.png)

- **Experimento:** carga líquida (*net load* = carga − geração PV), comparando a previsão usada pelo MPC e a realização da planta.
- **Legenda:** *Realized plant net load* (laranja, linha contínua): trajetória real da planta. *MPC predicted net load* (azul, linha tracejada): previsão usada pelo controlador (considerando `PV = 2200 kW`). A diferença entre as curvas reflete o erro de previsão + *mismatch* de PV.

### Fig. 3 – Estado de carga (C2)
![SOC](fig_soc_closed_loop_v2.png)

- **Experimento:** SOC medido da planta ao longo dos 7 dias sob o controlador incerto (C2).
- **Legenda:** *Plant SOC* (azul, linha contínua): SOC real da bateria. *MPC SOC targets (10 % / 90 %)* (linhas horizontais tracejadas e faixa sombreada): limites *soft* adotados na penalidade do MPC.

### Fig. 4 – Balanço de potências nas primeiras 72 h (C2)
![Potências](fig_power_72h_v2.png)

- **Experimento:** balanço horário de potência em degraus (*step*) da planta nos 3 primeiros dias (C2).
- **Legenda:**
  - **Fontes (+):** *PV generation* (laranja), *BESS discharge* (verde) e *Grid import* (vermelho-alaranjado).
  - **Cargas / Sumidouros (−):** *Local load* (cinza), *BESS charge* (azul escuro) e *Grid export* (azul claro).

### Fig. 5 – Custo acumulado e economia vs. C0
![Custo acumulado](fig_cumulative_cost_comparison_v2.png)

- **Experimento:** comparação econômica entre C0, C1, C2 e C3 ao longo da semana.
- **Legenda:**
  - **(a)** *Cumulative net cost (R$)*: custo líquido acumulado. Valores negativos indicam receita líquida.
  - **(b)** *Savings vs. C0 (R$)*: economia acumulada em relação ao cenário sem bateria (C0). Valores positivos indicam redução de custo.
  - C0 (preto tracejado), C3 (rosa traço-ponto), C2 (laranja) e C1 (verde).

---

## Executar

```bash
python teste_mpc_economico_microrrede.py
