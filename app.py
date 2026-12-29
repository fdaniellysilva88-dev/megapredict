"""Dashboard MegaPredict 5.0. Execute: streamlit run app.py"""
from pathlib import Path
from math import comb
import numpy as np
import pandas as pd
import streamlit as st
import modelo as m

st.set_page_config(page_title="MegaPredict | Laboratório de dados", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
BASE=Path(__file__).parent
FONTE="https://valorfinal.com.br/dados/loteria-megasena"
CAIXA="https://loterias.caixa.gov.br/Paginas/Mega-Sena.aspx"

@st.cache_data(show_spinner=False)
def importar(raw):
    return m.ler_base(raw)

@st.cache_data(show_spinner="Executando validação temporal...")
def avaliar_modelos(dados):
    return m.backtest(dados)

@st.cache_data(show_spinner=False)
def ajustar(dados):
    return m.estado_final(dados)

@st.cache_data(show_spinner="Validando modelos por edição da Mega da Virada...")
def avaliar_hibridos(dados):
    return m.backtest_hibrido(dados)

@st.cache_data(show_spinner=False)
def ajustar_hibridos(dados):
    return m.estado_hibrido(dados)

@st.cache_data(show_spinner="Simulando sorteios uniformes...")
def rodar_simulacao(jogos,n,semente):
    return m.simular_comparativo(dict(jogos),n,semente)

@st.cache_data(show_spinner="Contando subcombinações distintas...")
def cobertura(jogos):
    return m.cobertura_selecoes(jogos)

def pct(p,n=9):
    return f"{100*p:.{n}f}%".replace(".",",")

def inteiro(n):
    return f"{n:,}".replace(",",".")

def porcentagens(df,colunas):
    copia=df.copy()
    for c in colunas:
        copia[c]=copia[c].map(lambda v:f"{v:.9f}%".replace(".",","))
    return copia

def mostrar_jogo(jogo):
    st.markdown("  ".join(f"**{n:02}**" for n in sorted(jogo)))

def aviso():
    st.info("Projeto educacional. Em sorteios justos, todas as combinações de seis dezenas têm a mesma probabilidade. Os pesos dos modelos são hipóteses, não chances reais comprovadas.")

st.sidebar.title("MegaPredict")
st.sidebar.caption("LABORATÓRIO DE CIÊNCIA DE DADOS · 5.0")
pagina=st.sidebar.radio("Navegação",["Visão geral","Validação temporal","Análise Preditiva — Mega da Virada","Gerador de combinações","Calculadora","Simulação Monte Carlo","Dados e metodologia"],label_visibility="collapsed")
st.sidebar.divider()
arquivo=st.sidebar.file_uploader("Atualizar histórico (CSV)",type=["csv"],help="Use o histórico completo: concurso;data;dezenas. O CSV é usado para análise; nenhuma aposta é registrada.")
raw=arquivo.getvalue() if arquivo else (BASE/"data/megasena_1996_2026.csv").read_bytes()
try:
    dados=importar(raw)
except ValueError as e:
    st.sidebar.error(str(e))
    st.error("Não foi possível importar a base. Corrija o arquivo ou remova-o para voltar ao snapshot.")
    st.stop()

original=m.identidade(raw)==m.HASH_ORIGINAL
st.sidebar.caption(("Snapshot conferido" if original else "CSV importado, fonte não verificada")+" · "+dados.data.max().strftime("%d/%m/%Y"))
st.sidebar.caption("Seleções de 6 a 20 · sorteio de 6 dezenas")
st.title(pagina)
st.caption(f"MegaPredict 5.0 • Dados até {dados.data.max():%d/%m/%Y}")

if pagina=="Visão geral":
    a,b,c,d=st.columns(4)
    a.metric("Concursos",inteiro(len(dados)))
    b.metric("Dezenas processadas",inteiro(len(dados)*6))
    c.metric("Viradas identificadas",int(dados.virada.sum()))
    d.metric("Modelos gerais",len(m.CONFIGS))
    st.subheader("Frequência de cada dezena")
    anos=dados.data.dt.year
    if int(anos.min())!=int(anos.max()):
        i,f=st.slider("Período (ano civil)",int(anos.min()),int(anos.max()),(int(anos.min()),int(anos.max())))
    else:
        i=f=int(anos.min())
    recorte=dados[anos.between(i,f)]
    apenas=st.checkbox("Somente concursos da Mega da Virada identificados",False)
    if apenas:
        recorte=recorte[recorte.virada]
    if recorte.empty:
        st.warning("Não há concursos no recorte selecionado.")
    else:
        freq=m.frequencia(recorte)
        st.caption(f"{inteiro(len(recorte))} concursos no recorte. Referência teórica: 10% por dezena.")
        graf=freq.set_index("dezena")[["observada (%)","teórica (%)"]]
        st.line_chart(graf,color=["#167D78","#B58242"])
        l,r=st.columns(2)
        l.markdown("**Mais frequentes**")
        l.dataframe(freq.nlargest(8,"ocorrências")[["dezena","ocorrências","observada (%)"]],hide_index=True)
        r.markdown("**Menos frequentes**")
        r.dataframe(freq.nsmallest(8,"ocorrências")[["dezena","ocorrências","observada (%)"]],hide_index=True)
        st.download_button("Exportar frequência",freq.to_csv(index=False).encode("utf-8-sig"),"frequencia.csv","text/csv")
    aviso()

elif pagina=="Validação temporal":
    st.markdown("Os candidatos são escolhidos com os concursos de 2015 a 2020; o período a partir de 2021 fica reservado para o teste final. A probabilidade de cada concurso é calculada antes de incorporar o resultado.")
    st.dataframe(dados.groupby("particao",sort=False).agg(concursos=("concurso","size"),inicio=("data","min"),fim=("data","max")).reset_index(),hide_index=True)
    try:
        res=avaliar_modelos(dados)
    except ValueError as e:
        st.warning(str(e));st.stop()
    a,b=st.columns(2)
    a.metric("Modelo escolhido na validação",res["escolhido"])
    b.metric("Hipótese alternativa",res["alternativa"])
    st.subheader("Comparação probabilística")
    v=res["val"].set_index("modelo");t=res["teste"].set_index("modelo")
    chart=pd.DataFrame({"Validação":v.ganho_medio,"Teste final":t.ganho_medio})
    st.bar_chart(chart,color=["#167D78","#7B97B0"],horizontal=True)
    st.caption("Ganho log médio relativo ao uniforme: valores positivos favorecem a hipótese. A seleção não usa o teste final.")
    l,r=st.columns(2)
    l.markdown("**Validação — Log Loss (menor é melhor)**")
    l.dataframe(res["val"][["modelo","loss_media","ganho_medio"]].round(6),hide_index=True)
    r.markdown("**Teste final — Log Loss**")
    r.dataframe(res["teste"][["modelo","loss_media","ganho_medio"]].round(6),hide_index=True)
    lo,hi=res["ic"]
    st.markdown("**Incerteza da hipótese alternativa no teste**")
    st.write(f"Ganho log médio: {res['ganho']:+.6f} | IC bootstrap aproximado de 95%: [{lo:+.6f}; {hi:+.6f}]")
    if lo<=0<=hi:
        st.info("O intervalo inclui zero. O teste não demonstra superioridade da hipótese alternativa.")
    elif hi<0:
        st.info("Neste teste, a hipótese alternativa ficou abaixo da referência uniforme.")
    else:
        st.info("O intervalo ficou acima de zero neste teste. É necessário replicar em novos dados antes de concluir vantagem.")
    if not res["especiais"].empty:
        st.markdown("**Mega da Virada no teste final**")
        esp=res["especiais"].pivot(index="concurso",columns="modelo",values="log_loss").round(6)
        st.dataframe(esp)
        st.caption(f"Somente {len(esp)} concursos especiais identificados. Não há amostra suficiente para uma conclusão específica robusta.")
    st.download_button("Exportar métricas",pd.concat([res["val"],res["teste"]]).to_csv(index=False).encode("utf-8-sig"),"validacao.csv","text/csv")
    aviso()

elif pagina=="Análise Preditiva — Mega da Virada":
    st.markdown("Experimento: compare o histórico geral e as edições especiais para ordenar seleções fictícias. O histórico não altera a chance matemática em sorteios justos.")
    s=ajustar_hibridos(dados)
    a,b,c=st.columns(3)
    a.metric("Concursos no histórico geral",inteiro(s["geral"]["n"]))
    b.metric("Edições especiais identificadas",s["n_virada"])
    c.metric("Modelos candidatos",len(m.HIBRIDOS))
    st.caption("A base geral inclui as Viradas já realizadas; a base especial inclui apenas as edições identificadas. São resultados sorteados, não registros de apostas vencedoras.")
    try:
        res=avaliar_hibridos(dados)
    except ValueError as e:
        st.warning(str(e))
        res=None
    st.subheader("1. Validação antes de prever")
    if res:
        a,b=st.columns(2)
        a.metric("Melhor na validação",res["escolhido"])
        b.metric("Melhor candidato histórico",res["alternativa"])
        st.caption(f"Treino inicial: edições 2009–2014. Validação: {res['n_val']} edições (2015–2020). Teste final independente da seleção: {res['n_teste']} edições a partir de 2021. Cada previsão usa somente concursos anteriores.")
        chart=pd.DataFrame({"Validação":res["val"].set_index("modelo").ganho_medio,
                            "Teste final":res["teste"].set_index("modelo").ganho_medio})
        st.bar_chart(chart,color=["#167D78","#7B97B0"],horizontal=True)
        st.caption("Ganho log médio relativo ao modelo uniforme. Positivo favorece a hipótese, negativo favorece o uniforme. O teste final não escolhe o modelo.")
        a,b=st.columns(2)
        a.metric("Ganho log médio no teste",f"{res['ganho']:+.6f}")
        b.metric("Razão de evidência (e-valor)",f"{res['e_valor']:.4f}")
        if res["evidencia"]:
            st.warning("O candidato histórico pré-selecionado atingiu o limiar de evidência 20 neste teste. Isso não garante vantagem futura; são poucas edições e é necessária replicação com novos dados.")
        else:
            st.info("Não foi demonstrada vantagem preditiva do candidato histórico pré-selecionado. A referência uniforme permanece adequada. As seleções abaixo são hipóteses de estudo.")
        with st.expander("Detalhes da validação e teste"):
            st.dataframe(res["val"].round(6),hide_index=True)
            st.dataframe(res["teste"].round(6),hide_index=True)
            st.caption("O e-valor é o produto das razões P(modelo)/P(uniforme) para as seis dezenas observadas de cada edição de teste, para a alternativa escolhida exclusivamente na validação. Sob sorteios equiprováveis, limiar pré-fixado de 20 controla evidência falsa a 5% (desigualdade de Markov). Não é probabilidade de acerto nem de o modelo ser verdadeiro.")
            st.download_button("Exportar validação por edição",res["metricas"].to_csv(index=False).encode("utf-8-sig"),"validacao_virada.csv","text/csv")
    else:
        st.caption("Sem teste completo; os modelos são apenas exploratórios.")
    st.subheader("2. Combinações fictícias")
    opcoes=list(m.HIBRIDOS)
    default=opcoes.index(res["alternativa"]) if res else opcoes.index("Híbrido 75/25")
    modelo=st.selectbox("Hipótese para explorar",opcoes,index=default,help="O candidato histórico melhor na validação é pré-selecionado para facilitar o estudo. O modelo uniforme está disponível como referência. Nenhuma combinação é comprovadamente mais provável.")
    tipo,alpha=m.HIBRIDOS[modelo]
    if tipo is not None:
        st.caption(f"Ponderação dos escores: {100*(1-alpha):.0f}% histórico geral + {100*alpha:.0f}% Virada. "+("Histórico geral com decaimento de meia-vida de 200 concursos." if tipo=="recencia" else "Frequências suavizadas para reduzir o impacto da amostra pequena."))
    else:
        st.caption("Pesos iguais: todas as combinações de seis dezenas são equiprováveis.")
    l,r,k=st.columns(3)
    tamanho=int(l.slider("Dezenas por seleção",6,20,6,key="hib_tamanho"))
    q=int(r.number_input("Seleções distintas",min_value=1,max_value=100,value=5,key="hib_q"))
    seed=int(k.number_input("Semente (uniforme)",min_value=0,max_value=2**31-1,value=2026,key="hib_seed",disabled=modelo!="Uniforme"))
    jogos=m.selecoes_hibridas(s,modelo,q,seed,tamanho)
    resultado=m.tabela_hibrida(s,modelo,jogos)
    if modelo=="Uniforme":
        st.markdown("**Primeira seleção aleatória**")
    else:
        st.markdown("**Seleção de maior probabilidade sob a hipótese escolhida**")
    mostrar_jogo(jogos[0])
    p_hip=resultado.iloc[0]["hipótese de sena (%)"]/100
    p_real=m.prob_acertos(6,tamanho)
    a,b=st.columns(2)
    a.metric("Estimativa hipotética",pct(p_hip))
    b.metric("Chance matemática (sorteio justo)",pct(p_real))
    st.dataframe(porcentagens(resultado.round({"razão hipótese/justa":4}),["hipótese de sena (%)","sorteio justo (%)"]),hide_index=True)
    cov=cobertura(tuple(jogos))
    a,b=st.columns(2)
    a.metric("Subcombinações distintas cobertas",inteiro(cov["unicas"]))
    b.metric("Chance matemática conjunta",pct(cov["probabilidade"]))
    st.caption(f"{inteiro(cov['repetidas'])} repetições descontadas da chance conjunta. A coluna de hipótese é a probabilidade normalizada por seleção sob o modelo, não uma chance real maior.")
    st.download_button("Exportar seleções fictícias",resultado.to_csv(index=False).encode("utf-8-sig"),"selecoes_virada.csv","text/csv")
    st.subheader("3. Ranking das 60 dezenas")
    freq=m.ranking_hibrido(s,modelo)
    st.dataframe(freq.round(4),hide_index=True)
    st.caption("Frequências observadas são percentuais de concursos em que a dezena apareceu. A hipótese marginal é P(dezena estar entre as seis sorteadas) sob o modelo; a referência matemática é 10% para cada dezena.")
    st.download_button("Exportar ranking",freq.to_csv(index=False).encode("utf-8-sig"),"ranking_virada.csv","text/csv")
    with st.expander("Como o modelo combina os históricos"):
        st.markdown("Os pesos combinam frequências suavizadas (100 concursos equivalentes no geral e 20 na Virada; 20 no modelo de recência). A distribuição dos seis números é normalizada pelo produto dos pesos. Os pesos e os candidatos foram definidos antecipadamente; não são percentuais de precisão.")
        st.latex(r"w_i=(1-\alpha)\tilde f_{i,geral}+\alpha\tilde f_{i,Virada}")
        st.latex(r"P(S)=\frac{\prod_{i\in S}w_i}{\sum_{|T|=6}\prod_{j\in T}w_j}")
        st.caption("Para 7 a 20 dezenas, somamos a probabilidade de todos os subconjuntos de seis contidos na seleção.")
    aviso()

elif pagina=="Gerador de combinações":
    st.markdown("Gere seleções fictícias de 6 a 20 dezenas. Cada seleção cobre todos os subconjuntos de seis dezenas nela contidos.")
    try:
        res=avaliar_modelos(dados)
        st.caption(f"Escolhido na validação: {res['escolhido']} · alternativa: {res['alternativa']}")
        default=list(m.CONFIGS).index(res["escolhido"])
    except ValueError:
        default=0
        st.caption("Sem histórico suficiente para escolher um modelo por validação.")
    s=ajustar(dados)
    l,r=st.columns(2)
    modelo=l.selectbox("Modelo",list(m.CONFIGS),index=default)
    k=int(r.slider("Dezenas por seleção",6,20,6))
    l,r=st.columns(2)
    q=int(l.number_input("Seleções distintas",min_value=1,max_value=100,value=5,step=1))
    seed=int(r.number_input("Semente (modelo uniforme)",min_value=0,max_value=2**31-1,value=2026,step=1,disabled=modelo!="Uniforme"))
    jogos=m.gerar_selecoes(s,modelo,q,seed,k)
    resultado=m.tabela_selecoes(s,modelo,jogos)
    colunas=["hipótese (%)","sorteio justo (%)","quina (5 exatos, %)","quadra (4 exatos, %)"]
    st.dataframe(porcentagens(resultado,colunas),hide_index=True)
    cov=cobertura(tuple(jogos))
    a,b,c=st.columns(3)
    a.metric("Subcombinações (total bruto)",inteiro(cov["nominal"]))
    b.metric("Resultados distintos cobertos",inteiro(cov["unicas"]))
    c.metric("Sobreposição (repetições)",inteiro(cov["repetidas"]))
    a,b=st.columns(2)
    a.metric("Chance matemática de ao menos uma sena",pct(cov["probabilidade"]))
    b.metric("Equivalente aproximado",f"1 em {inteiro(round(m.TOTAL/cov['unicas']))}")
    st.caption("Seleções diferentes podem cobrir o mesmo resultado. A probabilidade conjunta usa a união das subcombinações, sem contá-las duas vezes. Quina e quadra na tabela significam exatamente 5 e 4 dezenas sorteadas na seleção, não quantidade de prêmios.")
    st.caption("A hipótese de sena para cada seleção é a soma das probabilidades das suas subcombinações de seis no modelo escolhido. Não é vantagem real demonstrada.")
    st.download_button("Exportar combinações",resultado.to_csv(index=False).encode("utf-8-sig"),"combinacoes_experimentais.csv","text/csv")
    aviso()

elif pagina=="Calculadora":
    st.markdown("Escolha de 6 a 20 dezenas diferentes e compare as probabilidades exatas de acertos com as hipóteses dos modelos.")
    tamanho=int(st.slider("Dezenas na seleção",6,20,6,key="calc_tamanho"))
    padrao=[5,10,17,33,36,58]
    padrao += [i for i in range(1,61) if i not in padrao][:tamanho-6]
    j=st.multiselect("Dezenas",list(range(1,61)),default=sorted(padrao),max_selections=tamanho,key=f"calc_j_{tamanho}")
    if len(j)!=tamanho:
        st.warning(f"Selecione exatamente {tamanho} dezenas.")
    else:
        mostrar_jogo(j)
        a,b,c=st.columns(3)
        a.metric("Sena (6 acertos)",pct(m.prob_acertos(6,tamanho)))
        b.metric("Quina (5 exatos)",pct(m.prob_acertos(5,tamanho),6))
        c.metric("Quadra (4 exatos)",pct(m.prob_acertos(4,tamanho),6))
        st.caption(f"{inteiro(comb(tamanho,6))} subcombinações de seis • Sena: aproximadamente 1 em {inteiro(round(m.TOTAL/comb(tamanho,6)))}. Os acertos contam dezenas distintas da seleção, não prêmios individuais.")
        st.markdown("**Probabilidade hipotética de conter as seis sorteadas**")
        st.dataframe(porcentagens(m.avaliar_jogo(ajustar(dados),j),["hipótese (%)","sorteio justo (%)"]),hide_index=True)
    st.subheader("Probabilidades por quantidade de dezenas")
    ks=range(6,21)
    comparacao=pd.DataFrame({
        "Dezenas":list(ks),
        "Combinações de 6":[comb(k,6) for k in ks],
        "Sena (%)":[100*m.prob_acertos(6,k) for k in ks],
        "Quina (5 exatos, %)":[100*m.prob_acertos(5,k) for k in ks],
        "Quadra (4 exatos, %)":[100*m.prob_acertos(4,k) for k in ks],
        "Sena: 1 em (aprox.)":[round(m.TOTAL/comb(k,6)) for k in ks]})
    st.dataframe(porcentagens(comparacao,["Sena (%)","Quina (5 exatos, %)","Quadra (4 exatos, %)"]),hide_index=True)
    st.caption("As chances são iguais para todas as seleções do mesmo tamanho num sorteio justo. Para várias seleções com possível sobreposição, use o Gerador, que calcula a cobertura distinta.")
    aviso()

elif pagina=="Simulação Monte Carlo":
    st.markdown("Simule sorteios justos de seis dezenas. Compare uma seleção personalizada com duas seleções do mesmo tamanho, geradas por histórico e aleatoriamente.")
    tamanho=int(st.slider("Dezenas na seleção",6,20,6,key="sim_tamanho"))
    padrao=[5,10,17,33,36,58]
    padrao += [i for i in range(1,61) if i not in padrao][:tamanho-6]
    j=st.multiselect("Combinação de referência",list(range(1,61)),default=sorted(padrao),max_selections=tamanho,key=f"sim_j_{tamanho}")
    a,b=st.columns(2)
    n=int(a.selectbox("Número de simulações",[1000,10000,100000,500000],index=2))
    seed=int(b.number_input("Semente aleatória",min_value=0,max_value=2**31-1,value=42))
    alternativa=st.selectbox("Modelo de histórico para comparação",[x for x in m.CONFIGS if x!="Uniforme"])
    if len(j)!=tamanho:
        st.warning(f"Selecione exatamente {tamanho} dezenas.")
    else:
        estado=ajustar(dados)
        h=m.gerar_selecoes(estado,alternativa,1,seed,tamanho)[0]
        u=m.gerar_uniforme(1,seed+1,tamanho)[0]
        jogos={"Personalizada":tuple(sorted(j)),"Histórico (hipótese)":h,"Aleatória":u}
        st.dataframe(pd.DataFrame([{"Método":nome,"Dezenas":" ".join(f"{x:02}" for x in jogo)} for nome,jogo in jogos.items()]),hide_index=True)
        dfs=rodar_simulacao(tuple(jogos.items()),n,seed)
        graf=pd.DataFrame({nome:df.set_index("acertos")["empírica (%)"] for nome,df in dfs.items()})
        graf["Teórica (todos)"]=dfs["Personalizada"].set_index("acertos")["teórica (%)"]
        st.bar_chart(graf)
        st.dataframe(porcentagens(dfs["Personalizada"],["empírica (%)","teórica (%)"]),hide_index=True)
        st.markdown("**Resultados no mesmo conjunto de sorteios**")
        resumo=pd.DataFrame([{"Método":nome,"6 acertos":int(df.loc[df.acertos==6,"simulados"].iloc[0]),
                                 "5 exatos":int(df.loc[df.acertos==5,"simulados"].iloc[0]),
                                 "4 exatos":int(df.loc[df.acertos==4,"simulados"].iloc[0])} for nome,df in dfs.items()])
        st.dataframe(resumo,hide_index=True)
        st.caption(f"Senas esperadas por seleção em {inteiro(n)} simulações: {n*m.prob_acertos(6,tamanho):.5f}. Todos os métodos têm a mesma distribuição teórica; diferenças simuladas são flutuações aleatórias, não evidência de capacidade preditiva.")
        export=pd.concat([df.assign(metodo=nome) for nome,df in dfs.items()],ignore_index=True)
        st.download_button("Exportar simulação",export.to_csv(index=False).encode("utf-8-sig"),"simulacao.csv","text/csv")
    aviso()

else:
    st.subheader("Proveniência e integridade")
    st.write(f"Período: {dados.data.min():%d/%m/%Y} a {dados.data.max():%d/%m/%Y} · {len(dados)} concursos")
    st.write("Arquivo original conferido pelo SHA-256 publicado." if original else "Arquivo carregado pelo usuário: a estrutura foi validada, mas sua fonte não foi verificada.")
    st.code(m.identidade(raw),language=None)
    st.markdown(f"Fonte primária: [CAIXA]({CAIXA}). Snapshot redistribuído pelo [ValorFinal]({FONTE}) sob licença CC BY 4.0, versão 16/12/2026. O download direto da Caixa não funcionou na coleta original. Os primeiros 2.797 concursos foram comparados com [uma segunda base pública](https://github.com/guilhermeasn/loteria.json/blob/master/data/megasena.json), sem divergências.")
    st.download_button("Baixar o CSV utilizado",raw,"historico_megasena.csv","text/csv")
    st.subheader("Amostra")
    st.dataframe(dados.tail(10),hide_index=True)
    st.subheader("Como os modelos são construídos")
    st.latex(r"P(S)=\frac{\prod_{i\in S} w_i}{\sum_{|T|=6}\prod_{j\in T} w_j}")
    st.write("O modelo atribui pesos positivos às dezenas e normaliza as probabilidades de todos os conjuntos possíveis; com pesos iguais, equivale à referência uniforme. Para uma seleção de k dezenas, a hipótese de acertar todas as seis é a soma dos pesos normalizados de seus subconjuntos de seis. A validação escolhe parâmetros antes do teste final. Frequência, recência e atraso são hipóteses, não relações de causalidade.")
    st.markdown("A aba **Análise Preditiva — Mega da Virada** utiliza sete candidatos adicionais e valida somente as edições especiais, por ano da edição (não ano civil do sorteio).")
    st.subheader("Combinatória: seleções de 6 a 20 dezenas")
    st.latex(r"P(X=r)=\frac{\binom{k}{r}\binom{60-k}{6-r}}{\binom{60}{6}}")
    st.write("O sorteio sempre contém seis dezenas; uma seleção de k dezenas cobre C(k,6) resultados. Para várias seleções, contamos os resultados distintos na união (sem multiplicar probabilidades quando há sobreposição).")
    st.markdown("**Limitações:** série via redistribuidor; somente 17 Viradas conhecidas até a edição 2025; candidatos simples; intervalo bootstrap aproximado. O upload valida estrutura, não autenticidade. Novas Viradas após 2025 não são marcadas automaticamente.")
    aviso()
