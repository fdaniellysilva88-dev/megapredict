"""Funções de dados e probabilidades do MegaPredict 3.0.
Não dependem da interface Streamlit; podem ser importadas em um notebook.
"""
from collections import Counter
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

def gerar_top(w,q):
    if not isinstance(q,int) or not 1<=q<=100:
        raise ValueError("Quantidade deve ser de 1 a 100.")
    ordem=sorted(range(60),key=lambda i:(-w[i],i))
    lw=np.log(w[ordem]);ini=tuple(range(6))
    heap=[(-sum(lw[i] for i in ini),ini)];vistos={ini};saida=[]
    while heap and len(saida)<q:
        _,pos=heapq.heappop(heap);saida.append(tuple(sorted(ordem[i]+1 for i in pos)))
        for i in range(6):
            a=list(pos);a[i]+=1
            if a[i]>=60 or (i<5 and a[i]>=a[i+1]):continue
            t=tuple(a)
            if t not in vistos:
                vistos.add(t);heapq.heappush(heap,(-sum(lw[j] for j in t),t))
    return saida

def gerar_uniforme(q,semente=2026):
    if not isinstance(q,int) or not 1<=q<=100:
        raise ValueError("Quantidade deve ser de 1 a 100.")
    rng=Random(semente);jogos=[]
    while len(jogos)<q:
        j=tuple(sorted(rng.sample(range(1,61),6)))
        if j not in jogos:
            jogos.append(j)
    return jogos

def tabela_jogos(s,m,q,semente=2026):
    w=pesos(s,m)
    jogos=gerar_uniforme(q,semente) if m=="Uniforme" else gerar_top(w,q)
    return pd.DataFrame([dict(combinação=" ".join(f"{n:02}" for n in j),
                              **{"hipótese (%)":100*prob(j,w),"sorteio justo (%)":100*P0})
                         for j in jogos])

def avaliar_jogo(s,j):
    j=validar_jogo(j)
    return pd.DataFrame([{"modelo":m,"hipótese (%)":100*prob(j,pesos(s,m)),
                          "sorteio justo (%)":100*P0} for m in CONFIGS])

def simular(jogo,n,semente=42):
    jogo=set(validar_jogo(jogo))
    if not isinstance(n,int) or not 1<=n<=500_000:
        raise ValueError("Use 1 a 500.000 simulações.")
    rng=Random(semente)
    c=Counter(len(jogo.intersection(rng.sample(range(1,61),6))) for _ in range(n))
    return pd.DataFrame([{"acertos":k,"simulados":c[k],"empírica (%)":100*c[k]/n,
                          "teórica (%)":100*math.comb(6,k)*math.comb(54,6-k)/TOTAL}
                         for k in range(7)])

def prob_acertos(k):
    return math.comb(6,k)*math.comb(54,6-k)/TOTAL
