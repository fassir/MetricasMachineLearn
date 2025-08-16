# Índice do Notebook

1. [Introdução](#introducao)
2. [Bibliotecas Necessárias](#bibliotecas-necessarias)
3. [Carregamento e Preparação dos Dados](#carregamento-e-preparacao-dos-dados)
4. [Construção dos Modelos](#construcao-dos-modelos)
5. [Treinamento dos Modelos](#treinamento-dos-modelos)
6. [Cálculo das Métricas](#calculo-das-metricas)
7. [Visualização da Matriz de Confusão](#visualizacao-da-matriz-de-confusao)
8. [Callbacks Personalizados e TensorBoard](#callbacks-personalizados-e-tensorboard)
9. [Histórico das Métricas por Época](#historico-das-metricas-por-epoca)
10. [Execução do TensorBoard](#execucao-do-tensorboard)

---

# Introducao

Este projeto apresenta um notebook para avaliação de modelos de classificação utilizando a base MNIST. São calculadas as principais métricas de desempenho (acurácia, sensibilidade, especificidade, precisão e F-score) a partir da matriz de confusão, permitindo análise detalhada por classe. O fluxo inclui preparação dos dados, construção e treinamento de redes neurais convolucionais, visualização dos resultados e registro das métricas por época.

---

# Bibliotecas Necessarias

As seguintes bibliotecas são utilizadas:
- **TensorFlow/Keras**: construção e treinamento dos modelos de redes neurais.
- **NumPy**: manipulação de arrays e cálculos matemáticos.
- **Matplotlib**: visualização de gráficos e imagens.
- **Seaborn**: visualização avançada de mapas de calor.
- **Pandas**: manipulação de dados tabulares.
- **io**: manipulação de buffers para imagens.
- **pprint**: exibição formatada de estruturas de dados.

---

# Carregamento e Preparacao dos Dados

Os dados do MNIST são carregados, normalizados e preparados para uso nos modelos. As imagens são redimensionadas e os rótulos definidos para as 10 classes (dígitos de 0 a 9).

---

# Construcao dos Modelos

São criados dois modelos de redes neurais convolucionais (CNN) utilizando Keras Sequential. As camadas incluem convolução, pooling, flatten e densas, com funções de ativação ReLU e Softmax.

---

# Treinamento dos Modelos

Os modelos são compilados com o otimizador Adam e a função de perda `sparse_categorical_crossentropy`. O treinamento é realizado por 5 épocas, com validação nos dados de teste.

---

# Calculo das Metricas

Após o treinamento, são calculadas as métricas de avaliação:
- **Acurácia**: (VP + VN) / N
- **Sensibilidade (Recall)**: VP / (VP + FN)
- **Especificidade**: VN / (VN + FP)
- **Precisão**: VP / (VP + FP)
- **F-score**: 2 * (Precisão * Sensibilidade) / (Precisão + Sensibilidade)

Essas métricas são extraídas da matriz de confusão para cada classe.

---

# Visualizacao da Matriz de Confusao

A matriz de confusão é calculada e normalizada, sendo exibida como mapa de calor para facilitar a interpretação dos resultados por classe.

---

# Callbacks Personalizados e TensorBoard

São utilizados callbacks para:
- Registrar métricas e histogramas no TensorBoard
- Salvar e visualizar a matriz de confusão por época
- Calcular e imprimir métricas por classe ao final de cada época

---

# Historico das Metricas por Epoca

Ao final do treinamento, o histórico das métricas por época é exibido de forma organizada, permitindo análise da evolução do desempenho do modelo.

---

# Execucao do TensorBoard

O TensorBoard é iniciado para visualização dos gráficos, imagens e métricas salvos durante o treinamento.

---

## Exemplos de Imagens da Matriz de Confusão

Abaixo estão exemplos ilustrativos de matrizes de confusão geradas durante o treinamento do modelo. Essas imagens ajudam a visualizar o desempenho do classificador para cada classe do MNIST.

### Exemplo 1: Matriz de Confusão Normalizada

![Exemplo de matriz de confusão normalizada](logs/images/cm/events.out.tfevents.1755379487.FASSIR.24928.1.v2)

**Legenda:**
- As linhas representam as classes verdadeiras (rótulos reais).
- As colunas representam as classes previstas pelo modelo.
- Os valores indicam a proporção de acertos e erros para cada classe.
- Tons mais escuros indicam maior precisão na classificação daquela classe.

### Exemplo 2: Matriz de Confusão após última época

![Matriz de confusão final](logs/images/cm/events.out.tfevents.1755381131.FASSIR.24928.9.v2)

**Legenda:**
- A diagonal principal mostra os acertos do modelo para cada classe.
- Valores fora da diagonal indicam erros de classificação (confusões entre classes).
- A análise visual permite identificar quais dígitos são mais confundidos pelo modelo.
