<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1F9BD4,50:2E75B6,100:16265F&height=200&section=header&text=MetricasMachineLearn&fontSize=46&fontColor=FFFFFF&fontAlignY=38&desc=Avaliação%20de%20Modelos%20de%20Classificação%20com%20MNIST&descAlignY=58&descSize=18&animation=fadeIn" width="100%"/>

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)

[![Dataset](https://img.shields.io/badge/dataset-MNIST%2070k%20amostras-FF6F00?style=flat-square)]()
[![Modelo](https://img.shields.io/badge/modelo-CNN%20Convolucional-D00000?style=flat-square)]()
[![Classes](https://img.shields.io/badge/classes-10%20dígitos%20(0–9)-2E75B6?style=flat-square)]()
[![Licença](https://img.shields.io/badge/licença-MIT-blue?style=flat-square)]()

</div>

---

## 📖 Sobre o Projeto

**MetricasMachineLearn** é um notebook completo de **avaliação de modelos de classificação** utilizando o dataset **MNIST** (dígitos manuscritos). O projeto implementa uma **Rede Neural Convolucional (CNN)** com TensorFlow/Keras e calcula métricas detalhadas por classe: acurácia, sensibilidade, especificidade, precisão e F-score. As visualizações incluem **heatmaps de matriz de confusão** e gráficos de evolução de métricas por época via TensorBoard.

> 📊 **Por que métricas por classe?** A acurácia global pode mascarar desempenho ruim em classes minoritárias. Analisar métricas individualmente por dígito revela padrões de confusão (ex: o modelo confunde "4" com "9") e orienta melhorias cirúrgicas no modelo.

---

## 🗂️ Estrutura do Projeto

```
MetricasMachineLearn/
├── 📓 Confusion_Matrix.ipynb   # Notebook principal completo
├── 📁 logs/                    # Logs TensorBoard (gerados durante treino)
│   └── fit/                   # Métricas por época
└── 📄 README.md
```

---

## 📊 Dataset MNIST

<div align="center">

| Atributo | Valor |
|----------|-------|
| **Total de amostras** | 70.000 imagens |
| **Treino** | 60.000 imagens |
| **Teste** | 10.000 imagens |
| **Dimensão** | 28×28 pixels (grayscale) |
| **Classes** | 10 (dígitos 0 a 9) |
| **Formato** | Array uint8 (0–255) |

```
Distribuição das Classes (aproximada):
0: ████████ 5.923  
1: ████████ 6.742  
2: ████████ 5.958  
3: ████████ 6.131  
4: ████████ 5.842  
5: ███████  5.421  
6: ████████ 5.918  
7: ████████ 6.265  
8: ████████ 5.851  
9: ████████ 5.949  
```

</div>

---

## 🧠 Arquitetura da CNN

<details>
<summary>🏗️ Estrutura da Rede Neural</summary>

```python
import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn_model(input_shape=(28, 28, 1), num_classes=10):
    model = models.Sequential([
        # Bloco Convolucional 1
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape,
                      name='conv1'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloco Convolucional 2
        layers.Conv2D(64, (3, 3), activation='relu', name='conv2'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloco Convolucional 3
        layers.Conv2D(64, (3, 3), activation='relu', name='conv3'),
        layers.BatchNormalization(),

        # Camadas Densas
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax', name='output')
    ], name='cnn_mnist')

    return model

model = build_cnn_model()
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()
```

```
Model: "cnn_mnist"
_________________________________________________________________
Layer (type)             Output Shape          Param #
=================================================================
conv1 (Conv2D)           (None, 26, 26, 32)    320
batch_norm_1             (None, 26, 26, 32)    128
max_pooling2d_1          (None, 13, 13, 32)    0
conv2 (Conv2D)           (None, 11, 11, 64)    18,496
batch_norm_2             (None, 11, 11, 64)    256
max_pooling2d_2          (None, 5, 5, 64)      0
conv3 (Conv2D)           (None, 3, 3, 64)      36,928
batch_norm_3             (None, 3, 3, 64)      256
flatten                  (None, 576)           0
dense (Dense)            (None, 128)           73,856
dropout (Dropout)        (None, 128)           0
output (Dense)           (None, 10)            1,290
=================================================================
Total params: 131,530
Trainable params: 131,146
Non-trainable params: 384
```

</details>

---

## 📐 Métricas por Classe

<details>
<summary>🧮 Fórmulas e Implementação</summary>

```python
import numpy as np

def calcular_metricas_por_classe(y_true, y_pred, num_classes=10):
    """
    Calcula acurácia, sensibilidade, especificidade, precisão e F-score
    para cada uma das 10 classes (dígitos).
    """
    resultados = {}
    
    for classe in range(num_classes):
        # Binarizar: classe atual vs. todas as outras
        tp = np.sum((y_pred == classe) & (y_true == classe))   # Verdadeiro Positivo
        tn = np.sum((y_pred != classe) & (y_true != classe))   # Verdadeiro Negativo
        fp = np.sum((y_pred == classe) & (y_true != classe))   # Falso Positivo
        fn = np.sum((y_pred != classe) & (y_true == classe))   # Falso Negativo

        sensibilidade = tp / (tp + fn) if (tp + fn) > 0 else 0   # Recall
        especificidade = tn / (tn + fp) if (tn + fp) > 0 else 0
        precisao      = tp / (tp + fp) if (tp + fp) > 0 else 0
        fscore        = 2 * (precisao * sensibilidade) / (precisao + sensibilidade) \
                        if (precisao + sensibilidade) > 0 else 0
        acuracia      = (tp + tn) / (tp + tn + fp + fn)

        resultados[f'Dígito {classe}'] = {
            'Acurácia':      round(acuracia, 4),
            'Sensibilidade': round(sensibilidade, 4),
            'Especificidade':round(especificidade, 4),
            'Precisão':      round(precisao, 4),
            'F-Score':       round(fscore, 4)
        }

    return resultados
```

</details>

---

## 📏 Definição das Métricas

<div align="center">

| Métrica | Fórmula | O que mede |
|---------|---------|-----------|
| **Acurácia** | (TP + TN) / Total | Taxa geral de acertos |
| **Sensibilidade (Recall)** | TP / (TP + FN) | Capacidade de detectar a classe (evitar FN) |
| **Especificidade** | TN / (TN + FP) | Capacidade de rejeitar outras classes (evitar FP) |
| **Precisão** | TP / (TP + FP) | Qualidade das predições positivas |
| **F-Score (F1)** | 2×(P×R)/(P+R) | Média harmônica entre Precisão e Recall |

</div>

---

## 🔥 Visualizações — Matriz de Confusão

<details>
<summary>📊 Código do Heatmap com Seaborn/Matplotlib</summary>

```python
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(y_true, y_pred, classes, title='Matriz de Confusão'):
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # Valores absolutos
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                ax=axes[0], linewidths=0.5)
    axes[0].set_title('Contagens Absolutas', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Classe Real')
    axes[0].set_xlabel('Classe Predita')

    # Valores normalizados (%)
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='YlOrRd',
                xticklabels=classes, yticklabels=classes,
                ax=axes[1], linewidths=0.5)
    axes[1].set_title('Proporções Normalizadas', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Classe Real')
    axes[1].set_xlabel('Classe Predita')

    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
```

</details>

---

## ⚙️ Callbacks e TensorBoard

<details>
<summary>🛠️ Callbacks Personalizados</summary>

```python
from tensorflow.keras.callbacks import (
    TensorBoard, ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
)
import datetime

# Log directory com timestamp
log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

callbacks = [
    # TensorBoard — métricas em tempo real
    TensorBoard(
        log_dir=log_dir,
        histogram_freq=1,       # Histogramas de pesos por época
        write_graph=True,
        update_freq='epoch'
    ),

    # Salvar melhor modelo
    ModelCheckpoint(
        filepath='models/best_model.keras',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),

    # Parar treino antecipadamente
    EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True
    ),

    # Reduzir LR ao platô
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
]

# Iniciar TensorBoard no terminal:
# tensorboard --logdir logs/fit
```

</details>

---

## 🧰 Stack Tecnológico

<div align="center">

[![My Skills](https://skillicons.dev/icons?i=python,tensorflow,git&theme=dark)](https://skillicons.dev)

</div>

<div align="center">

[![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white)]()
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)]()
[![Seaborn](https://img.shields.io/badge/Seaborn-4B8BBE?style=flat-square)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square)]()
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy)]()

</div>

---

## 🚀 Como Executar

```bash
# 1. Clone o repositório
git clone https://github.com/fassir/MetricasMachineLearn.git
cd MetricasMachineLearn

# 2. Ambiente virtual
python -m venv venv
source venv/bin/activate

# 3. Instale dependências
pip install tensorflow keras numpy matplotlib seaborn scikit-learn jupyter

# 4. Abra o notebook
jupyter notebook Confusion_Matrix.ipynb

# 5. Visualize métricas no TensorBoard (após treino)
tensorboard --logdir logs/fit
# Acesse http://localhost:6006
```

---

## 📚 Referências

- [TensorFlow — Image Classification](https://www.tensorflow.org/tutorials/images/classification)
- [Keras Callbacks API](https://keras.io/api/callbacks/)
- [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- [Seaborn Heatmap](https://seaborn.pydata.org/generated/seaborn.heatmap.html)

---

## 👤 Autor

<div align="center">

**Fabio Piassi**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/fabio-piassi)
[![GitHub](https://img.shields.io/badge/GitHub-171515?style=for-the-badge&logo=github&logoColor=white)](https://github.com/fassir)

</div>

---

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:16265F,50:2E75B6,100:1F9BD4&height=120&section=footer" width="100%"/>
