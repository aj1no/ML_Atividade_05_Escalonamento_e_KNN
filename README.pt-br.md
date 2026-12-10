# Escalonamento de Atributos e K-NN — Aprendizado de Máquina I

*[Read in English](README.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aj1no/ML_Atividade_05_Escalonamento_e_KNN/blob/main/atividade_pratica_ml_semana5_colab.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![License MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

Este repositório contém a resolução prática da **Atividade da Semana 5 — Aprendizado de Máquina I**, focada no estudo aprofundado sobre o impacto do **Escalonamento de Atributos** (`MinMaxScaler` vs. `StandardScaler`), **Invariância em Árvores de Decisão**, **Sensibilidade a Outliers**, **Prevenção de Data Leakage** e **Otimização do Hiperparâmetro $k$ no K-NN** utilizando o dataset *Breast Cancer Wisconsin*.

---

## Informações Acadêmicas

* **Curso:** Ciência de Dados
* **Disciplina:** Aprendizado de Máquina I
* **Professor:** Prof. Me. Mateus Guilherme Fuini
* **Aluno:** Rodolfo Vinicius Cima Takemoto

---

## Objetivos e Roteiro da Atividade

1. **Carregar e Conhecer o Dataset:** Importar o *Breast Cancer Wisconsin* (`load_breast_cancer`), analisar a distribuição do target binário e mapear atributos com ordens de grandeza díspares.
2. **Partição Estratificada (80/20):** Dividir dados preservando a proporção de classes com `stratify=y` e garantir isolamento estrito do conjunto de teste contra *Data Leakage*.
3. **Baseline sem Escalonamento:** Treinar um `KNeighborsClassifier(n_neighbors=5)` com dados originais e registrar as métricas (Accuracy, Precision, Recall, F1).
4. **Normalização Min-Max:** Ajustar o `MinMaxScaler` no treino e transformar treino/teste, comparando com o baseline.
5. **Padronização Z-score:** Ajustar o `StandardScaler` no treino e avaliar o K-NN.
6. **Análise de Impacto Geométrico:** Comparar visualmente (dispersão 2D) as transformações nos atributos e explicar o motivo da alteração de métricas.
7. **Comparação com Árvore de Decisão:** Demonstrar a invariância de modelos baseados em ordenação e partição ortogonal frente ao escalonamento (`np.array_equal == True`).
8. **Investigação de Data Leakage:** Executar propositalmente a transformação incorreta em todo o dataset antes da partição e contrastar com a prática correta.
9. **Impacto de Outliers:** Inserir um valor extremo sintético e avaliar o comportamento de compressão do `MinMaxScaler` vs. distorção no `StandardScaler`.
10. **Ajuste Fino do Hiperparâmetro $k$:** Varrer $k \in \{1, 3, 5, 7, 9, 11, 15\}$, traçar curvas de complexidade e diagnosticar o dilema viés-variância.

---

## Resumo Comparativo dos Modelos

| Configuração / Algoritmo | Accuracy | Precision | Recall | F1-Score | Status / Observação |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **K-NN ($k=5$) sem Escala (Baseline)** | `0.9123` | `0.9429` | `0.9167` | `0.9296` | Distorcido pelas variáveis de grande amplitude |
| **K-NN ($k=5$) + MinMaxScaler** | `0.9825` | `0.9730` | `1.0000` | `0.9863` | Salto de +5,67 p.p. no F1-score |
| **K-NN ($k=5$) + StandardScaler** | `0.9561` | `0.9589` | `0.9722` | `0.9655` | Desempenho equilibrado com Z-score |
| **Árvore de Decisão (Sem Escala)** | `0.9123` | `0.9559` | `0.9028` | `0.9286` | Linha de base para partição ortogonal |
| **Árvore de Decisão (MinMax / Standard)** | `0.9123` | `0.9559` | `0.9028` | `0.9286` | Predições 100% idênticas (Invariante) |
| **K-NN Otimizado ($k=3$ + StandardScaler)** | **`0.9825`** | **`0.9730`** | **`1.0000`** | **`0.9863`** | **Melhor modelo (Maior F1 Teste e Gap Mínimo)** |

---

## Ferramentas Utilizadas

Em conformidade com a transparência requerida nas atividades acadêmicas:

* **Ambiente de Desenvolvimento:** Google Colaboratory / Antigravity IDE (Python 3.11 / Jupyter Kernel).
* **Bibliotecas Principais:** `scikit-learn` (modelagem e métricas), `pandas` & `numpy` (manipulação de dados), `matplotlib` & `seaborn` (visualização gráfica).
* **Assistência de IA (Antigravity / Gemini):** Apoio na estruturação do pipeline experimental, formatação dos relatórios técnicos e automação de versionamento via GitHub MCP.

---

## Como Executar

1. Clone o repositório:
   ```bash
   git clone https://github.com/aj1no/ML_Atividade_05_Escalonamento_e_KNN.git
   cd ML_Atividade_05_Escalonamento_e_KNN
   ```

2. Crie e ative um ambiente virtual:
   ```bash
   python -m venv venv
   source venv/bin/activate  # Linux/macOS
   # ou
   .\venv\Scripts\activate  # Windows
   ```

3. Instale as dependências:
   ```bash
   pip install scikit-learn pandas numpy matplotlib seaborn jupyter
   ```

4. Inicie o Jupyter Notebook ou abra no Google Colab:
   ```bash
   jupyter notebook atividade_pratica_ml_semana5_colab.ipynb
   ```

---

## Licença

Este projeto está sob a licença [MIT](LICENSE).
