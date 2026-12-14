import numpy as np
import osqp
import scipy.sparse as sp

class MPC_Economico:
    def __init__(self,
                 capacidade_maxima_bateria_wh,
                 eficiencia_carga,
                 eficiencia_descarga,
                 potencia_nominal_pv_w,
                 horizonte_predicao,
                 horizonte_controle,
                 peso_lambda,
                 potencia_bateria_min_w,
                 potencia_bateria_max_w,
                 delta_potencia_bateria_max_w,
                 irradiancia_referencia_w_m2=1000.0,
                 passo_tempo_segundos=3600.0,
                 soc_minimo=0.0,
                 soc_maximo=1.0,
                 peso_penalidade_soc=1e6
                ):

        N2, Nu = horizonte_predicao, horizonte_controle

        self.horizonte_predicao = N2
        self.horizonte_controle = Nu
        self.peso_lambda = peso_lambda

        self.potencia_bateria_min_w = potencia_bateria_min_w
        self.potencia_bateria_max_w = potencia_bateria_max_w
        self.delta_potencia_bateria_max_w = delta_potencia_bateria_max_w
        
        if not (0.0 <= soc_minimo <= 1.0):
            raise ValueError(f"soc_minimo deve estar no intervalo [0.0, 1.0]. Valor recebido: {soc_minimo}")
        if not (0.0 <= soc_maximo <= 1.0):
            raise ValueError(f"soc_maximo deve estar no intervalo [0.0, 1.0]. Valor recebido: {soc_maximo}")
        if soc_minimo > soc_maximo:
            raise ValueError(f"soc_minimo ({soc_minimo}) não pode ser maior que soc_maximo ({soc_maximo}).")

        self.soc_minimo = soc_minimo
        self.soc_maximo = soc_maximo
        self.peso_penalidade_soc = peso_penalidade_soc

        # --- Parâmetros fixos do modelo linear interno de predição --- #
        self._potencia_nominal_pv_w = potencia_nominal_pv_w
        self._irradiancia_referencia_w_m2 = irradiancia_referencia_w_m2
        self._passo_tempo_segundos = passo_tempo_segundos

        self.eficiencia_carga = eficiencia_carga
        self.eficiencia_descarga = eficiencia_descarga
        
        passo_horas = self._passo_tempo_segundos / 3600.0
        self._ganho_soc_k = -(passo_horas) / capacidade_maxima_bateria_wh
        
        self._matriz_m                  = self._construir_matriz_dinamica_potencia(Nu, Nu)
        self._matriz_l2                 = np.tril(np.ones((N2, N2)))
        self._matriz_soma_cumulativa_nu = np.tril(np.ones((Nu, Nu)))

        self._ultimo_delta_u_otimo = None

    # ------------------------------------------------------------------ #
    # Getters (para inspeção/depuração do preditor interno)
    # ------------------------------------------------------------------ #
    def get_ganho_soc_k(self):    return self._ganho_soc_k
        
    @staticmethod
    def _construir_matriz_dinamica_potencia(N2, Nu):
        M = np.zeros((N2, Nu))
        for j in range(N2):
            limite = min(j + 1, Nu)
            M[j, :limite] = 1.0
        return M

    # ------------------------------------------------------------------ #
    # Núcleo da predição modelo de equacao a diferencas:
    # ------------------------------------------------------------------ #
    def _predizer_trajetorias_virtual_for(self,
                                  soc_atual, 
                                  potencia_virtual_anterior, 
                                  irradiancia_futura_w_m2, 
                                  carga_futura_w, 
                                  delta_u_virtual):
    
        N2 = self.horizonte_predicao
        Nu = self.horizonte_controle
        
        potencia_virtual_predita    = np.zeros(Nu)
        potencia_real_predita       = np.zeros(Nu)
        soc_predito                 = np.zeros(N2)
        potencia_rede_predita_w     = np.zeros(N2)
        
        # PV predito
        potencia_pv_predita_w = self._potencia_nominal_pv_w * (
            np.clip(irradiancia_futura_w_m2, 0.0, None) / self._irradiancia_referencia_w_m2)
    
        soc_k = soc_atual
        p_bat_virtual_k = potencia_virtual_anterior
        
        for k in range(N2):
            du_k = delta_u_virtual[k] if k < Nu else 0.0
            p_bat_virtual_k = p_bat_virtual_k + du_k
            potencia_virtual_predita[k] = p_bat_virtual_k
            
            soc_k = soc_k + self._ganho_soc_k * p_bat_virtual_k
            soc_predito[k] = soc_k
        
            if p_bat_virtual_k > 0:
                p_bat_real_k = p_bat_virtual_k * self.eficiencia_descarga
            else:
                p_bat_real_k = p_bat_virtual_k / self.eficiencia_carga
                
            potencia_real_predita[k] = p_bat_real_k
            
            potencia_rede_predita_w[k] = carga_futura_w[k] - potencia_pv_predita_w[k] - p_bat_real_k
    
        return potencia_real_predita, soc_predito, potencia_rede_predita_w
    
    def _predizer_trajetorias_virtual_matriz(self,
                                  soc_atual,
                                  potencia_virtual_anterior,
                                  irradiancia_futura_w_m2,
                                  carga_futura_w,
                                  delta_u_virtual):

            N2 = self.horizonte_predicao
            
            potencia_pv_predita_w = self._potencia_nominal_pv_w * (
                np.clip(irradiancia_futura_w_m2, 0.0, None) / self._irradiancia_referencia_w_m2)
            
            potencia_virtual_predita = (potencia_virtual_anterior * np.ones(N2) +
                                         self._matriz_m @ delta_u_virtual)
    
            soc_predito = (soc_atual * np.ones(N2) +
                           self._ganho_soc_k * (self._matriz_l2 @ potencia_virtual_predita))
    
            potencia_real_predita = np.where(
                potencia_virtual_predita > 0,
                potencia_virtual_predita * self.eficiencia_descarga,
                potencia_virtual_predita / self.eficiencia_carga
            )
    
            potencia_rede_predita_w = carga_futura_w - potencia_pv_predita_w - potencia_real_predita
    
            return potencia_real_predita, soc_predito, potencia_rede_predita_w

    def _custo_economico(self, potencia_rede_predita_w, preco_compra, preco_venda):
 
        passo_horas = self._passo_tempo_segundos / 3600.0
        energia_rede_kwh = (potencia_rede_predita_w * passo_horas) / 1000.0

        custo = np.where(
            potencia_rede_predita_w >= 0.0,
            energia_rede_kwh * preco_compra,
            energia_rede_kwh * preco_venda,
        )
        
        return np.sum(custo)

    def calcular_u(self,
                    soc_atual, # y - saida da planta
                    potencia_bateria_anterior, # u - sinal de controle
                    irradiancia_futura_w_m2, # q1 - perturbacao da planta
                    carga_futura_w, # q2 - perturbacao da planta
                    preco_compra_futuro_reais_kwh, # q3 - perturbacao da planta
                    preco_venda_futuro_reais_kwh): # q4 - perturbacao da planta

        if potencia_bateria_anterior > 0:
            potencia_bateria_anterior /= self.eficiencia_descarga
        else:
            potencia_bateria_anterior *= self.eficiencia_carga

        N2 = self.horizonte_predicao
        Nu = self.horizonte_controle
        I = np.eye(N2)
        passo_horas = self._passo_tempo_segundos / 3600.0

        # --- Normalizacao: potencias do QP em por unidade (base s [W]) --- #
        s = self.potencia_bateria_max_w
        v_prev_pu = potencia_bateria_anterior / s

        potencia_pv_w = self._potencia_nominal_pv_w * (
            np.clip(irradiancia_futura_w_m2, 0.0, None) / self._irradiancia_referencia_w_m2)
        carga = np.asarray(carga_futura_w, dtype=float)
        preco_compra = np.asarray(preco_compra_futuro_reais_kwh, dtype=float) * np.ones(N2)
        preco_venda = np.asarray(preco_venda_futuro_reais_kwh, dtype=float) * np.ones(N2)

        # --------------------------------------------------------------- #
        # Variaveis (potencias em pu, base s; eps em unidades de SOC):
        # x = [delta_u (Nu), p_dis (N2), p_cha (N2),
        #      g_imp (N2), g_exp (N2), eps (1)]
        # --------------------------------------------------------------- #
        n = Nu + 4 * N2 + 1
        i_du = 0
        i_pd = Nu
        i_pc = Nu + N2
        i_gi = Nu + 2 * N2
        i_ge = Nu + 3 * N2
        i_eps = Nu + 4 * N2

        # Custo (R$): 0.5 x'Px + q'x, com W = s * pu
        diag_P = np.zeros(n)
        diag_P[i_du:i_du + Nu] = 2.0 * self.peso_lambda * s**2
        diag_P[i_eps] = 2.0 * self.peso_penalidade_soc   # peso da folga
        P = sp.diags(diag_P, format='csc')

        q = np.zeros(n)
        q[i_gi:i_gi + N2] = preco_compra * passo_horas / 1000.0 * s
        q[i_ge:i_ge + N2] = -preco_venda * passo_horas / 1000.0 * s

        # Restricoes: l <= A x <= u
        ganho_L2M = self._ganho_soc_k * s * (self._matriz_l2 @ self._matriz_m)
        ganho_L2_prev = self._ganho_soc_k * s * (self._matriz_l2 @ (v_prev_pu * np.ones(N2)))

        A = np.zeros((N2 + N2 + N2 + N2 + Nu + n, n))
        l = np.zeros(A.shape[0])
        u = np.zeros(A.shape[0])
        r = 0

        # (1) v = v_anterior + M du  ->  M du - p_dis + p_cha = -v_anterior   [pu]
        A[r:r + N2, i_du:i_du + Nu] = self._matriz_m
        A[r:r + N2, i_pd:i_pd + N2] = -I
        A[r:r + N2, i_pc:i_pc + N2] = I
        l[r:r + N2] = u[r:r + N2] = -v_prev_pu
        r += N2

        # (2) balanco de potencia [pu]
        A[r:r + N2, i_gi:i_gi + N2] = I
        A[r:r + N2, i_ge:i_ge + N2] = -I
        A[r:r + N2, i_pd:i_pd + N2] = self.eficiencia_descarga * I
        A[r:r + N2, i_pc:i_pc + N2] = -I / self.eficiencia_carga
        l[r:r + N2] = u[r:r + N2] = (carga - potencia_pv_w) / s
        r += N2

        # (3) SOC + eps >= soc_min   (soft)
        A[r:r + N2, i_du:i_du + Nu] = ganho_L2M
        A[r:r + N2, i_eps] = 1.0
        l[r:r + N2] = self.soc_minimo - soc_atual - ganho_L2_prev
        u[r:r + N2] = np.inf
        r += N2

        # (4) SOC - eps <= soc_max   (soft)
        A[r:r + N2, i_du:i_du + Nu] = ganho_L2M
        A[r:r + N2, i_eps] = -1.0
        l[r:r + N2] = -np.inf
        u[r:r + N2] = self.soc_maximo - soc_atual - ganho_L2_prev
        r += N2

        # (5) limites da potencia virtual acumulada [pu]
        A[r:r + Nu, i_du:i_du + Nu] = self._matriz_soma_cumulativa_nu
        l[r:r + Nu] = self.potencia_bateria_min_w / s - v_prev_pu
        u[r:r + Nu] = self.potencia_bateria_max_w / s - v_prev_pu
        r += Nu

        # (6) bounds das variaveis (eps >= 0 incluso)
        A[r:r + n, :] = np.eye(n)
        l[r:r + n] = 0.0
        u[r:r + n] = np.inf
        u[r + i_eps] = 0.05
        l[r:r + Nu] = -self.delta_potencia_bateria_max_w / s
        u[r:r + Nu] = self.delta_potencia_bateria_max_w / s

        prob = osqp.OSQP()
        prob.setup(P, q, sp.csc_matrix(A), l, u,
                   eps_abs=1e-6, eps_rel=1e-6, max_iter=20000,
                   polish=True, verbose=False)
        resultado = prob.solve()
        #print(resultado.info.status, resultado.info.status_val, resultado.info.iter)

        melhor_delta_u = None
        melhor_custo = np.inf

        # --------------------------//-------------------------------------
        # Fallback: se o otimizador nao convergir, mantem a potencia anterior (delta_u = 0).
        # status_val: 1 = solved, 2 = solved inaccurate
        if resultado.info.status_val in (1, 2) and resultado.x is not None:
            if resultado.info.obj_val < melhor_custo:
                melhor_custo = resultado.info.obj_val
                melhor_delta_u = resultado.x[:Nu]

        if melhor_delta_u is None:
            delta_u_efetivo = 0.0
        else:
            delta_u_efetivo = melhor_delta_u[0] * s   # volta de pu para W
        # --------------------------//-------------------------------------
        
        potencia_virtual_aplicada = potencia_bateria_anterior + delta_u_efetivo
        
        if potencia_virtual_aplicada > 0:
            potencia_real_comando = potencia_virtual_aplicada * self.eficiencia_descarga
        else:
            potencia_real_comando = potencia_virtual_aplicada / self.eficiencia_carga
        
        potencia_real_comando = np.clip(potencia_real_comando,
                                        self.potencia_bateria_min_w,
                                        self.potencia_bateria_max_w)
        
        return potencia_real_comando