"""Dashboard MegaPredict 3.0. Execute: streamlit run app.py"""
from pathlib import Path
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

@st.cache_data(show_spinner="Simulando sorteios uniformes...")
def rodar_simulacao(jogo,n,semente):
    return m.simular(jogo,n,semente)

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
st.sidebar.caption("LABORATÓRIO DE CIÊNCIA DE DADOS · 3.0")
pagina=st.sidebar.radio("Navegação",["Visão geral","Validação temporal","Gerador de combinações","Calculadora","Simulação Monte Carlo","Dados e metodologia"],label_visibility="collapsed")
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
st.sidebar.caption("6 de 60 · 50.063.860 combinações")
st.title(pagina)
st.caption(f"MegaPredict 3.0 • Dados até {dados.data.max():%d/%m/%Y}")

if pagina=="Visão geral":
    a,b,c,d=st.columns(4)
    a.metric("Concursos",inteiro(len(dados)))
    b.metric("Dezenas processadas",inteiro(len(dados)*6))
    c.metric("Viradas identificadas",int(dados.virada.sum()))
    d.metric("Modelos",len(m.CONFIGS))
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

elif pagina=="Gerador de combinações":
    st.markdown("Gere combinações distintas como exercício computacional. O modelo uniforme é a referência matemática; os demais representam hipóteses experimentais.")
    try:
        res=avaliar_modelos(dados)
        st.caption(f"Escolhido na validação: {res['escolhido']} · alternativa: {res['alternativa']}")
        default=list(m.CONFIGS).index(res["escolhido"])
    except ValueError:
        default=0
        st.caption("Sem histórico suficiente para escolher um modelo por validação.")
    s=ajustar(dados)
    l,r,k=st.columns(3)
    modelo=l.selectbox("Modelo",list(m.CONFIGS),index=default)
    q=int(r.number_input("Combinações distintas",min_value=1,max_value=100,value=5,step=1))
    seed=int(k.number_input("Semente (modelo uniforme)",min_value=0,max_value=2**31-1,value=2026,step=1,disabled=modelo!="Uniforme"))
    resultado=m.tabela_jogos(s,modelo,q,seed)
    st.dataframe(porcentagens(resultado,["hipótese (%)","sorteio justo (%)"]),hide_index=True)
    st.metric("Probabilidade matemática de coincidir com uma das combinações",pct(q*m.P0))
    st.caption("A probabilidade hipotética corresponde à distribuição de pesos do modelo. Os jogos de maior peso podem compartilhar dezenas; empates são arbitrários.")
    st.download_button("Exportar combinações",resultado.to_csv(index=False).encode("utf-8-sig"),"combinacoes_experimentais.csv","text/csv")
    aviso()

elif pagina=="Calculadora":
    st.markdown("Escolha seis dezenas diferentes e compare a probabilidade matemática com as hipóteses do modelo.")
    j=st.multiselect("Dezenas",list(range(1,61)),default=[5,10,17,33,36,58],max_selections=6)
    if len(j)!=6:
        st.warning("Selecione exatamente seis dezenas.")
    else:
        mostrar_jogo(j)
        a,b,c=st.columns(3)
        a.metric("Sena (6 acertos)",pct(m.P0));b.metric("Quina (5 exatos)",pct(m.prob_acertos(5),6));c.metric("Quadra (4 exatos)",pct(m.prob_acertos(4),6))
        st.caption(f"Sena: 1 em {inteiro(m.TOTAL)}. Quina e quadra são probabilidades de exatamente 5 e 4 acertos.")
        st.dataframe(porcentagens(m.avaliar_jogo(ajustar(dados),j),["hipótese (%)","sorteio justo (%)"]),hide_index=True)
    st.subheader("Probabilidade de pelo menos uma sena")
    n=int(st.number_input("Quantidade de combinações diferentes",min_value=1,max_value=100,value=5))
    st.metric("Chance matemática",pct(n*m.P0),help="Combinações diferentes são eventos mutuamente exclusivos num único concurso.")
    st.caption(f"Aproximadamente 1 em {inteiro(round(m.TOTAL/n))}.")
    aviso()

elif pagina=="Simulação Monte Carlo":
    st.markdown("Simule sorteios justos com Python. Compare a frequência empírica de acertos com a distribuição hipergeométrica exata.")
    j=st.multiselect("Combinação de referência",list(range(1,61)),default=[5,10,17,33,36,58],max_selections=6,key="sim_j")
    a,b=st.columns(2)
    n=int(a.selectbox("Número de simulações",[1000,10000,100000,500000],index=2))
    seed=int(b.number_input("Semente aleatória",min_value=0,max_value=2**31-1,value=42))
    if len(j)!=6:
        st.warning("Selecione seis dezenas.")
    else:
        df=rodar_simulacao(tuple(sorted(j)),n,seed)
        st.bar_chart(df.set_index("acertos")[["empírica (%)","teórica (%)"]],color=["#167D78","#B58242"])
        st.dataframe(porcentagens(df,["empírica (%)","teórica (%)"]),hide_index=True)
        st.metric("Senas observadas na simulação",inteiro(int(df.loc[df.acertos==6,"simulados"].iloc[0])))
        st.caption(f"Número esperado de senas nessas {inteiro(n)} simulações: {n*m.P0:.5f}. Observar zero é esperado; a combinatória é mais precisa para eventos raros.")
        st.download_button("Exportar simulação",df.to_csv(index=False).encode("utf-8-sig"),"simulacao.csv","text/csv")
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
    st.write("O modelo atribui pesos positivos às dezenas e normaliza as probabilidades de todos os conjuntos possíveis; com pesos iguais, equivale à referência uniforme. A validação escolhe parâmetros antes do teste final. Frequência, recência e atraso são hipóteses, não relações de causalidade.")
    st.markdown("**Limitações:** série via redistribuidor; somente 17 Viradas conhecidas até a edição 2025; candidatos simples; intervalo bootstrap aproximado. O upload valida estrutura, não autenticidade. Novas Viradas após 2025 não são marcadas automaticamente.")
    aviso()
