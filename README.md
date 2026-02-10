# HR Employee Attrition Prediction 👥

Este projeto utiliza técnicas de Data Science e Machine Learning para abordar o problema de rotatividade de funcionários (turnover). O objetivo é identificar os principais fatores que levam à saída de colaboradores e construir modelos preditivos para antecipar essa decisão.

## 📋 Descrição do Projeto
O notebook `hr-department-prediction.ipynb` analisa um conjunto de dados de Recursos Humanos contendo informações demográficas, níveis de satisfação e dados relacionados ao trabalho. O projeto simula um caso de negócios onde a retenção de talentos é crítica para evitar os altos custos de contratação e treinamento.

## 🏢 Contexto do Negócio
A contratação e retenção de funcionários são processos caros e complexos. O notebook destaca que:
- Empresas investem significativamente (15-20% do salário) para substituir funcionários.
- A perda de "Top Talents" impacta a produtividade e o moral da equipe.
- O objetivo é prever a variável `Attrition` (Atrito/Saída).

## 🚀 Fluxo de Trabalho
1.  **Análise Exploratória de Dados (EDA)**:
    - Verificação de valores nulos e estatísticas descritivas.
    - Visualização de correlações e distribuições (ex: Idade, Distância de Casa, Cargo).
    - Insights: Funcionários mais jovens e Representantes de Vendas tendem a ter maior taxa de saída.
2.  **Pré-processamento**:
    - Codificação de variáveis categóricas (One-Hot Encoding) para atributos como `BusinessTravel`, `Department`, `JobRole`, etc.
    - Normalização dos dados utilizando `MinMaxScaler`.
3.  **Modelagem**:
    - **Deep Learning**: Construção de uma Rede Neural Artificial (ANN) utilizando TensorFlow/Keras (Sequential model com camadas Dense e Dropout).
    - **Machine Learning Clássico**: Implementação de Regressão Logística e Random Forest Classifier para comparação.
4.  **Avaliação**:
    - Uso de Matriz de Confusão e Relatórios de Classificação (Precision, Recall, F1-Score).

## 🛠️ Tecnologias Utilizadas
- **Python**: Linguagem principal.
- **Pandas & NumPy**: Manipulação e limpeza de dados.
- **Seaborn & Matplotlib**: Visualização de dados (Heatmaps, Histogramas).
- **Scikit-learn**: Pré-processamento, divisão de dados e modelos clássicos (Logistic Regression, Random Forest).
- **TensorFlow/Keras**: Construção e treinamento da Rede Neural.

## 📈 Principais Resultados
- O modelo de **Regressão Logística** apresentou o melhor desempenho geral em termos de acurácia (~89%) para este conjunto de dados específico.
- A Rede Neural obteve uma performance competitiva (~87%), mas a simplicidade da Regressão Logística se mostrou eficaz para este problema binário.
- Fatores como "Distância de Casa", "Estado Civil (Solteiro)" e "Cargo" demonstraram forte influência na decisão de saída.

## 💻 Como executar o notebook
1.  Instale as dependências:
    ```bash
    pip install -r requirements.txt
    ```
2.  Certifique-se de que o arquivo `Human_Resources.csv` esteja no mesmo diretório (ou ajuste o caminho no notebook).
3.  Execute o notebook em um ambiente Jupyter ou Google Colab.