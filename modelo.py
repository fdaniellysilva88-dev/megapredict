"""Funções de dados e probabilidades do MegaPredict 5.0.
Não dependem da interface Streamlit; podem ser importadas em um notebook.
"""
from collections import Counter
from itertools import combinations
from random import Random
import hashlib
import heapq
import io
import math

import numpy as np
import pandas as pd

COLS = [f"d{i}" for i in range(1, 7)]
TOTAL = math.comb(60, 6)
P0 = 1 / TOTAL
HASH_ORIGINAL = "b6eb1d9e9245270099107fa759c71e740c60622bf45f59e3c7463c789c88d4d5"
VIRADA = {2009:1140,2010:1245,2011:1350,2012:1455,2013:1560,2014:1665,
          2015:1775,2016:1890,2017:2000,2018:2110,2019:2220,2020:2330,
          2021:2440,2022:2550,2023:2670,2024:2810,2025:2955}
CONFIGS = {
    "Uniforme": ("uniforme", 0, 0),
    "Frequentes (30)": ("freq", 30, 1),
    "Frequentes (300)": ("freq", 300, 1),
    "Raras (30)": ("freq", 30, -1),
    "Raras (300)": ("freq", 300, -1),
    "Recentes (50)": ("ema50", 20, 1),
    "Recentes (200)": ("ema200", 20, 1),
    "Atrasadas (suave)": ("atraso", .05, 1),
    "Atrasadas (forte)": ("atraso", .15, 1),
}

def validar_jogo(jogo):
    """Exige seis dezenas inteiras, diferentes, no intervalo 1–60."""
    j = tuple(jogo)
    if (len(j) != 6 or len(set(j)) != 6 or
        any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 60 for n in j)):
        raise ValueError("Informe seis inteiros distintos entre 1 e 60.")
    return tuple(sorted(map(int, j)))

def ler_base(raw):
    """Importa o esquema do snapshot. Rejeita lacunas, formatos e valores inválidos."""
    if not raw or len(raw) > 10_000_000:
        raise ValueError("O CSV deve ter conteúdo e no máximo 10 MB.")
    try:
        origem = pd.read_csv(io.BytesIO(raw), sep=";", dtype=str, encoding="utf-8-sig")
        if not {"concurso","data","dezenas"}.issubset(origem.columns):
            raise ValueError("O CSV deve ter as colunas concurso;data;dezenas, separadas por ponto e vírgula.")
        if origem[["concurso","data","dezenas"]].isna().any().any() or origem.empty:
            raise ValueError("Há valores vazios ou a base está vazia.")
        if not origem.concurso.str.fullmatch(r"[1-9][0-9]*").all():
            raise ValueError("Número de concurso inválido.")
        concursos = origem.concurso.astype(int)
        datas = pd.to_datetime(origem.data, format="%Y-%m-%d", errors="raise")
        if not origem.data.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all():
            raise ValueError("Datas devem estar no formato AAAA-MM-DD.")
        jogos = [validar_jogo(tuple(map(int, j.split()))) for j in origem.dezenas]
        dados = pd.DataFrame(jogos, columns=COLS)
        dados.insert(0, "data", datas)
        dados.insert(0, "concurso", concursos)
        dados = dados.sort_values("concurso").reset_index(drop=True)
        if dados.concurso.tolist() != list(range(1, len(dados) + 1)):
            raise ValueError("Os concursos devem ser únicos e formar a sequência de 1 ao último, sem lacunas.")
        if not dados.data.is_monotonic_increasing:
            raise ValueError("Datas não acompanham a ordem dos números de concurso.")
        if dados.data.iloc[0] != pd.Timestamp("1996-03-11"):
            raise ValueError("Use a série completa desde o primeiro concurso, em 11/03/1996.")
        dados["virada"] = dados.concurso.isin(VIRADA.values())
        dados["particao"] = np.where(dados.data.dt.year <= 2014, "Treino inicial",
                           np.where(dados.data.dt.year <= 2020, "Validação", "Teste final"))
        return dados
    except (ValueError, TypeError, UnicodeError, pd.errors.ParserError) as e:
        raise ValueError(f"Base inválida: {e}") from e

def identidade(raw):
    return hashlib.sha256(raw).hexdigest()

def frequencia(dados):
    if len(dados)==0:
        raise ValueError("O período não contém concursos.")
    s = pd.Series(dados[COLS].to_numpy().ravel()).value_counts().reindex(range(1,61),fill_value=0)
    return pd.DataFrame({"dezena": range(1,61), "ocorrências": s.to_numpy(),
                         "observada (%)": s.to_numpy()*100/len(dados), "teórica (%)": 10.0})

def iniciar():
    return dict(cont=np.zeros(60),ema50=np.zeros(60),ema200=np.zeros(60),ultimo=np.full(60,-1,dtype=int),n=0)

def atualizar(s,j):
    idx=np.array(validar_jogo(j),dtype=int)-1
    s["cont"][idx]+=1
    for chave,meia in [("ema50",50),("ema200",200)]:
        s[chave]*=0.5**(1/meia)
        s[chave][idx]+=1
    s["ultimo"][idx]=s["n"]
    s["n"]+=1

def estado_final(dados):
    s=iniciar()
    for j in dados[COLS].itertuples(index=False,name=None):
        atualizar(s,j)
    return s

def pesos(s,m):
    tipo,param,sinal=CONFIGS[m]
    if tipo=="uniforme":
        return np.ones(60)
    if tipo=="freq":
        w=(s["cont"]+param)**sinal
    elif tipo.startswith("ema"):
        w=(s[tipo]+param)**sinal
    else:
        w=np.exp(param*np.clip((s["n"]-1-s["ultimo"])/10-1,-1,4))
    return w/w.mean()

def normalizador(w,k=6):
    """Soma simétrica elementar: O(60 × 6)."""
    e=np.zeros(k+1)
    e[0]=1
    for v in w:
        e[1:]+=v*e[:-1]
    return float(e[k])

def logp(j,w):
    return float(np.log(w[np.array(validar_jogo(j))-1]).sum()-np.log(normalizador(w)))

def prob(j,w):
    return math.exp(logp(j,w))

def backtest(dados):
    """Avalia antes de atualizar; fixa o candidato na validação."""
    if not {"Treino inicial","Validação","Teste final"} <= set(dados.particao):
        raise ValueError("Para comparar os modelos, a série precisa incluir concursos de 2021 ou posteriores.")
    s=iniciar()
    linhas=[]
    for r in dados.itertuples(index=False):
        j=tuple(getattr(r,c) for c in COLS)
        if r.particao!="Treino inicial":
            for m in CONFIGS:
                lp=logp(j,pesos(s,m))
                linhas.append(dict(concurso=r.concurso,particao=r.particao,virada=r.virada,
                                   modelo=m,log_loss=-lp,ganho_log=lp+math.log(TOTAL)))
        atualizar(s,j)
    metricas=pd.DataFrame(linhas)
    resumo=metricas.groupby(["particao","modelo"]).agg(n=("concurso","size"),loss_media=("log_loss","mean"),ganho_medio=("ganho_log","mean")).reset_index()
    val=resumo[resumo.particao=="Validação"].sort_values("loss_media").reset_index(drop=True)
    teste=resumo[resumo.particao=="Teste final"].sort_values("loss_media").reset_index(drop=True)
    escolhido=val.iloc[0].modelo
    alternativa=val[val.modelo!="Uniforme"].iloc[0].modelo
    g=metricas[(metricas.particao=="Teste final")&(metricas.modelo==alternativa)].sort_values("concurso").ganho_log.to_numpy()
    # Bootstrap circular em blocos de 20 concursos; não é uma prova de independência.
    rng=np.random.default_rng(42)
    n=len(g)
    B,L=2000,min(20,n)
    inicios=rng.integers(0,n,size=(B,math.ceil(n/L)))
    indices=((inicios[:,:,None]+np.arange(L))%n).reshape(B,-1)[:,:n]
    ic=np.quantile(g[indices].mean(axis=1),[.025,.975])
    especiais=metricas[(metricas.particao=="Teste final")&metricas.virada&metricas.modelo.isin(["Uniforme",alternativa])]
    return dict(val=val,teste=teste,escolhido=escolhido,alternativa=alternativa,ic=ic,ganho=float(g.mean()),especiais=especiais)

def validar_selecao(jogo):
    """Valida um conjunto fictício com 6–20 dezenas (o sorteio continua tendo seis)."""
    j = tuple(jogo)
    if (not 6 <= len(j) <= 20 or len(set(j)) != len(j) or
        any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= n <= 60 for n in j)):
        raise ValueError("Informe de 6 a 20 inteiros distintos entre 1 e 60.")
    return tuple(sorted(map(int, j)))

def validar_tamanho(k):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 6 <= k <= 20:
        raise ValueError("O tamanho deve ser de 6 a 20 dezenas.")
    return int(k)

def prob_acertos(acertos, tamanho=6):
    """Probabilidade de exatamente r interseções entre seleção de k e sorteio de 6."""
    k=validar_tamanho(tamanho)
    if isinstance(acertos,bool) or not isinstance(acertos,(int,np.integer)) or not 0<=acertos<=6:
        raise ValueError("O número de acertos deve ser de 0 a 6.")
    return math.comb(k,acertos)*math.comb(60-k,6-acertos)/TOTAL

def prob_selecao(j,w):
    """P(sorteio de seis contido na seleção), somando todas as subcombinações."""
    j=validar_selecao(j)
    return normalizador(w[np.array(j)-1],6)/normalizador(w,6)

def gerar_top(w,q,tamanho=6):
    if not isinstance(q,int) or not 1<=q<=100:
        raise ValueError("Quantidade deve ser de 1 a 100.")
    k=validar_tamanho(tamanho)
    ordem=sorted(range(60),key=lambda i:(-w[i],i))
    ordenados=w[ordem]
    # O numerador e_6 é monotônico em cada peso positivo, inclusive quando k>6.
    def score(pos):
        return -normalizador(ordenados[list(pos)],6)
    ini=tuple(range(k))
    heap=[(score(ini),ini)];vistos={ini};saida=[]
    while heap and len(saida)<q:
        _,pos=heapq.heappop(heap);saida.append(tuple(sorted(ordem[i]+1 for i in pos)))
        for i in range(k):
            a=list(pos);a[i]+=1
            if a[i]>=60 or (i<k-1 and a[i]>=a[i+1]):continue
            t=tuple(a)
            if t not in vistos:
                vistos.add(t);heapq.heappush(heap,(score(t),t))
    return saida

def gerar_uniforme(q,semente=2026,tamanho=6):
    if not isinstance(q,int) or not 1<=q<=100:
        raise ValueError("Quantidade deve ser de 1 a 100.")
    k=validar_tamanho(tamanho)
    rng=Random(semente);jogos=[];vistos=set()
    while len(jogos)<q:
        j=tuple(sorted(rng.sample(range(1,61),k)))
        if j not in vistos:
            jogos.append(j);vistos.add(j)
    return jogos

def gerar_selecoes(s,modelo,q,semente=2026,tamanho=6):
    return gerar_uniforme(q,semente,tamanho) if modelo=="Uniforme" else gerar_top(pesos(s,modelo),q,tamanho)

def tabela_selecoes(s,modelo,jogos):
    w=pesos(s,modelo)
    linhas=[]
    for j in jogos:
        j=validar_selecao(j)
        linhas.append({"combinação":" ".join(f"{n:02}" for n in j),
                       "dezenas":len(j),"subcombinações":math.comb(len(j),6),
                       "hipótese (%)":100*prob_selecao(j,w),
                       "sorteio justo (%)":100*prob_acertos(6,len(j)),
                       "quina (5 exatos, %)":100*prob_acertos(5,len(j)),
                       "quadra (4 exatos, %)":100*prob_acertos(4,len(j))})
    return pd.DataFrame(linhas)

def tabela_jogos(s,m,q,semente=2026,tamanho=6):
    return tabela_selecoes(s,m,gerar_selecoes(s,m,q,semente,tamanho))

def avaliar_jogo(s,j):
    j=validar_selecao(j)
    return pd.DataFrame([{"modelo":m,"hipótese (%)":100*prob_selecao(j,pesos(s,m)),
                          "sorteio justo (%)":100*prob_acertos(6,len(j))} for m in CONFIGS])

def cobertura_selecoes(jogos):
    """Conta resultados de seis distintos cobertos pela união, sem dupla contagem.
    Cada resultado vira uma máscara de até 60 bits; no máximo 100 × C(20,6).
    """
    js=[validar_selecao(j) for j in jogos]
    if not 1<=len(js)<=100:
        raise ValueError("Use de 1 a 100 seleções.")
    partes=[]
    for j in set(js):
        bits=[1<<(n-1) for n in j]
        partes.append(np.fromiter((sum(c) for c in combinations(bits,6)),
                                  dtype=np.uint64,count=math.comb(len(j),6)))
    total=sum(math.comb(len(j),6) for j in js)
    unicas=int(np.unique(np.concatenate(partes)).size)
    return {"nominal":total,"unicas":unicas,"repetidas":total-unicas,"probabilidade":unicas/TOTAL}

def simular(jogo,n,semente=42):
    return simular_comparativo({"Referência":jogo},n,semente)["Referência"]

def simular_comparativo(jogos,n,semente=42):
    """Aplica os mesmos sorteios justos a todas as seleções de referência."""
    selecoes={nome:set(validar_selecao(j)) for nome,j in jogos.items()}
    if not isinstance(n,int) or not 1<=n<=500_000:
        raise ValueError("Use 1 a 500.000 simulações.")
    rng=Random(semente)
    contagens={nome:Counter() for nome in selecoes}
    for _ in range(n):
        sorteio=rng.sample(range(1,61),6)
        for nome,j in selecoes.items():
            contagens[nome][len(j.intersection(sorteio))]+=1
    return {nome:pd.DataFrame([{"acertos":r,"simulados":contagens[nome][r],
                "empírica (%)":100*contagens[nome][r]/n,
                "teórica (%)":100*prob_acertos(r,len(j))} for r in range(7)])
            for nome,j in selecoes.items()}


# Candidatos fixados antes da avaliação. O parâmetro é a ponderação da
# frequência da Virada, e o modo define a frequência do histórico geral.
HIBRIDOS = {
    "Uniforme": (None, 0.0),
    "Geral (100%)": ("frequencia", 0.0),
    "Híbrido 90/10": ("frequencia", 0.10),
    "Híbrido 75/25": ("frequencia", 0.25),
    "Híbrido 50/50": ("frequencia", 0.50),
    "Virada (100%)": ("frequencia", 1.0),
    "Recência geral 75/25": ("recencia", 0.25),
}
EDICAO_VIRADA = {concurso: ano for ano, concurso in VIRADA.items()}

def iniciar_hibrido():
    return {"geral": iniciar(), "virada": np.zeros(60), "n_virada": 0}

def atualizar_hibrido(s, j, especial):
    j = validar_jogo(j)
    atualizar(s["geral"], j)
    if especial:
        s["virada"][np.array(j) - 1] += 1
        s["n_virada"] += 1

def estado_hibrido(dados):
    s = iniciar_hibrido()
    for r in dados.itertuples(index=False):
        atualizar_hibrido(s, tuple(getattr(r,c) for c in COLS), r.virada)
    return s

def pesos_hibridos(s, modelo):
    tipo, alpha = HIBRIDOS[modelo]
    if tipo is None:
        return np.ones(60)
    g = s["geral"]
    # Suavização uniforme pré-fixada: 100 concursos gerais, 20 Viradas.
    # Essas pseudo-observações reduzem oscilações e evitam pesos nulos.
    if tipo == "recencia":
        decaimento = 0.5 ** (1 / 200)
        massa = (1 - decaimento ** g["n"]) / (1 - decaimento)
        pg = (g["ema200"] + 20 * 0.1) / (massa + 20)
    else:
        pg = (g["cont"] + 100 * 0.1) / (g["n"] + 100)
    pv = (s["virada"] + 20 * 0.1) / (s["n_virada"] + 20)
    w = (1-alpha) * pg + alpha * pv
    return w / w.mean()

def marginais(w):
    """P(dezena pertence ao sorteio de seis) sob a distribuição normalizada."""
    z = normalizador(w,6)
    return np.array([w[i] * normalizador(np.delete(w,i),5) / z for i in range(60)])

def ranking_hibrido(s, modelo):
    w = pesos_hibridos(s, modelo)
    g = s["geral"]
    nv = s["n_virada"]
    freq_g = 100*g["cont"]/g["n"] if g["n"] else np.full(60,np.nan)
    freq_v = 100*s["virada"]/nv if nv else np.full(60,np.nan)
    f = pd.DataFrame({
        "dezena":range(1,61),
        "ocorrências geral":g["cont"].astype(int),
        "frequência geral (%)":freq_g,
        "ocorrências Virada":s["virada"].astype(int),
        "frequência Virada (%)":freq_v,
        "hipótese marginal (%)":100*marginais(w),
        "referência justa (%)":10.0,
    })
    return f.sort_values(["hipótese marginal (%)","dezena"],ascending=[False,True]).reset_index(drop=True)

def backtest_hibrido(dados):
    """Somente Viradas são pontuadas; previsão antes de atualizar cada concurso.
    Usa o ANO DA EDIÇÃO (2025 foi sorteada em 01/01/2026).
    A seleção do candidato usa SOMENTE 2015–2020; teste final: 2021–2025.
    """
    s = iniciar_hibrido()
    linhas = []
    for r in dados.itertuples(index=False):
        j = tuple(getattr(r,c) for c in COLS)
        if r.virada:
            edicao = EDICAO_VIRADA[r.concurso]
            particao = "Treino inicial" if edicao <= 2014 else ("Validação" if edicao <= 2020 else "Teste final")
            if particao != "Treino inicial":
                for modelo in HIBRIDOS:
                    w = pesos_hibridos(s, modelo)
                    lp = logp(j,w)
                    ganho = 0.0 if modelo == "Uniforme" else lp + math.log(TOTAL)
                    linhas.append({"edição":edicao,"concurso":r.concurso,"partição":particao,
                                    "modelo":modelo,"geral anterior":s["geral"]["n"],
                                    "Viradas anteriores":s["n_virada"],
                                    "log_loss":math.log(TOTAL)-ganho,"ganho_log":ganho})
        atualizar_hibrido(s,j,r.virada)
    metricas = pd.DataFrame(linhas)
    if metricas.empty:
        raise ValueError("Ainda não há edições suficientes para validar o modelo híbrido.")
    v = metricas[metricas["partição"]=="Validação"]
    t = metricas[metricas["partição"]=="Teste final"]
    if v["edição"].nunique() != 6 or t.empty:
        raise ValueError("A avaliação exige as seis Viradas de 2015–2020 e ao menos uma edição de teste a partir de 2021.")
    def resumir(f):
        return f.groupby("modelo").agg(edições=("edição","size"),ganho_medio=("ganho_log","mean"),
                                       loss_media=("log_loss","mean")).reset_index()
    val = resumir(v).sort_values(["loss_media","modelo"]).reset_index(drop=True)
    teste = resumir(t).sort_values(["loss_media","modelo"]).reset_index(drop=True)
    escolhido = val.iloc[0]["modelo"]
    # A alternativa não uniforme é definida uma única vez, na validação.
    alternativa = val[val.modelo != "Uniforme"].iloc[0]["modelo"]
    g = t[t.modelo == alternativa].sort_values("edição").ganho_log.to_numpy()
    # Razão de verossimilhanças sequencial (e-valor). Sob sorteios justos,
    # a esperança condicional de cada razão é 1, mesmo com pesos atualizados
    # usando somente o passado. Limiar pré-fixado 20: evidência a 5%.
    evalor = float(np.exp(g.sum()))
    return {"val":val,"teste":teste,"escolhido":escolhido,"alternativa":alternativa,
            "ganho":float(g.mean()),"e_valor":evalor,"n_val":len(v)//len(HIBRIDOS),
            "n_teste":len(g),"evidencia":evalor>=20,"metricas":metricas}

def selecoes_hibridas(s, modelo, q, semente=2026, tamanho=6):
    w = pesos_hibridos(s,modelo)
    return gerar_uniforme(q,semente,tamanho) if modelo=="Uniforme" else gerar_top(w,q,tamanho)

def tabela_hibrida(s, modelo, jogos):
    w = pesos_hibridos(s,modelo)
    linhas = []
    for i,j in enumerate(jogos,1):
        j = validar_selecao(j)
        hipotese = prob_selecao(j,w)
        justa = prob_acertos(6,len(j))
        linhas.append({"ordem":i,"seleção":" ".join(f"{n:02}" for n in j),
                       "dezenas":len(j),"subcombinações":math.comb(len(j),6),
                       "hipótese de sena (%)":100*hipotese,
                       "sorteio justo (%)":100*justa,
                       "razão hipótese/justa":hipotese/justa})
    return pd.DataFrame(linhas)
