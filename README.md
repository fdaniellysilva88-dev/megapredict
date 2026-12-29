# MegaPredict 4.0

**Ciência de dados aplicada à Mega-Sena — estudo educacional, não previsão de ganhos.**

Um laboratório em Python e Streamlit para investigar se hipóteses de frequência, recência e atraso conseguem superar a referência matemática uniforme em testes temporais. A aplicação analisa o histórico, compara nove modelos probabilísticos e gera seleções fictícias de 6 a 20 dezenas.

## Como executar no computador

Recomendado: Python 3.12. Extraia o ZIP, abra um terminal **na pasta que contém app.py** e execute:

    python -m venv .venv

Ative o ambiente virtual:

- Windows (PowerShell): .venv\Scripts\Activate.ps1
- Linux/macOS: source .venv/bin/activate

Instale as dependências e inicie:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

A aplicação abre no navegador, normalmente em http://localhost:8501. Para sair, use Ctrl+C no terminal. Não é necessário cadastro nem acesso à internet depois da instalação dos pacotes.

## O que foi desenvolvido

| Tela | Função |
|---|---|
| Visão geral | 60 dezenas, filtros de ano e Virada, frequência observada e teórica |
| Validação temporal | Escolha na validação, resultados fora da amostra, Log Loss, ganho relativo e bootstrap |
| Gerador | 1 a 100 seleções fictícias de 6 a 20, escolha de modelo, cobertura distinta e exportação |
| Calculadora | 6 a 20 dezenas personalizadas, sena/quina/quadra exatas, hipóteses e tabela comparativa |
| Simulação | 1.000 a 500.000 sorteios uniformes; comparação personalizada, histórica e aleatória no mesmo conjunto de sorteios |
| Dados e metodologia | Fonte, hash, amostras, importação de CSV e explicação do modelo |

O histórico original está incluído na pasta data. Para importar uma atualização, utilize um CSV UTF-8 com as colunas separadas por ponto e vírgula:

    concurso;data;dezenas
    1;1996-03-11;4 5 30 33 41 52

A base deve conter todos os concursos desde 1, sem lacunas, seis inteiros distintos entre 1 e 60 por linha, com data AAAA-MM-DD e ordem cronológica. A validação verifica a estrutura, não a autenticidade. A lista de Viradas é conhecida até a edição 2025 e não marca futuras edições automaticamente.

## Estrutura

- app.py — interface, controles e visualizações.
- modelo.py — limpeza de dados, distribuição normalizada, validação, bootstrap, gerador e simulação.
- data/megasena_1996_2026.csv — snapshot original (3.099 concursos).
- data/FONTES.md — proveniência, hash e licença da base.
- MegaPredict_v2.ipynb — notebook anterior, anotado e executado, para estudo.
- tests/ — testes de matemática, dados e interface.
- .streamlit/config.toml — tema e limite de CSV.
- requirements.txt — dependências verificadas.

## Metodologia

Treino inicial: 1996–2014. Validação: 2015–2020. Teste final: 2021 até o corte da base. A avaliação segue uma janela crescente, sem incorporar o resultado de um concurso antes de calcular sua probabilidade.

De nove candidatos, o uniforme foi o melhor na validação. O melhor candidato alternativo nessa partição (Recentes 50) apresentou ganho log médio de -0,009659 no teste final, com intervalo bootstrap de 95% aproximado [-0,021340; +0,001917]. O intervalo inclui zero; não demonstramos vantagem preditiva. Somente cinco Viradas estão contidas no teste final.

A probabilidade hipotética decorre de uma distribuição normalizada sobre conjuntos de seis dezenas. A chance matemática de cada combinação em um sorteio justo é 1 em 50.063.860. Nenhuma estratégia de seleção altera a chance real de uma combinação de seis. Uma seleção de k dezenas cobre C(k,6) resultados diferentes. Para exatamente r acertos, a distribuição hipergeométrica é C(k,r) × C(60−k,6−r) / C(60,6). Para várias seleções, o gerador conta a união dos resultados cobertos com máscaras de 60 bits; a chance conjunta é a cobertura distinta dividida por C(60,6), evitando duplicações. Sob o modelo experimental, a chance de uma seleção conter o sorteio é a soma normalizada dos produtos dos pesos de todos os seus subconjuntos de seis. A quina e a quadra exibidas correspondem a exatamente cinco e quatro acertos na seleção, não a premiações individuais. As regras de recência, frequência e atraso são experimentais.

## Testes

Com o ambiente ativado, execute na raiz do projeto:

    python -m unittest discover -s tests -v

Os testes incluem navegação nas seis telas, seleções de 6 a 20 dezenas, cálculo hipergeométrico, cobertura sem duplicação, normalização das hipóteses, simulação comparativa e reprodução do backtest.

## Portfólio e publicação

Aplicativo: https://megapredict.streamlit.app/

Repositório: https://github.com/fdaniellysilva88-dev/megapredict

O aplicativo está hospedado no Streamlit Community Cloud (Python 3.12, arquivo de entrada app.py). Projeto educacional; nenhuma aposta é executada. A base continua com o corte original de 15/12/2026.

## Fontes e dados

Fonte primária: Caixa Econômica Federal — https://loterias.caixa.gov.br/Paginas/Mega-Sena.aspx

Fonte efetivamente usada: ValorFinal, Histórico da Mega-Sena, versão de 16/12/2026, concursos 1–3.099, dados de 11/03/1996 a 15/12/2026 — https://valorfinal.com.br/dados/loteria-megasena — licença CC BY 4.0. O download direto da Caixa retornou 404; o hash do snapshot coincide com o publicado, e os primeiros 2.797 concursos foram conferidos com uma segunda fonte. Detalhes em data/FONTES.md.
