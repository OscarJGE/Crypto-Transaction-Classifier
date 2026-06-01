# 🔍 Detección de Lavado de Dinero en Bitcoin
### Clasificación de transacciones ilícitas con Machine Learning

Este proyecto aplica modelos de Machine Learning sobre el dataset **Elliptic** para identificar transacciones de Bitcoin potencialmente relacionadas con lavado de dinero. Se comparan dos algoritmos (KNN y Árbol de Decisión) con diferentes conjuntos de características (10 y 15 variables) para encontrar el modelo más eficiente.

---

## 📁 Estructura del proyecto

```
ProyectoFinal/
├── data/                          # Dataset descargado de Kaggle
│   └── elliptic_bitcoin_dataset/
│       └── elliptic_bitcoin_dataset/
│           ├── elliptic_txs_features.csv
│           ├── elliptic_txs_classes.csv
│           └── elliptic_txs_edgelist.csv
│
├── src/                           # Código de descarga y clasificación
│   ├── Download_dataset.py        # Descarga el dataset desde Kaggle
│   └── classify_unknowns.py       # Clasifica transacciones desconocidas
│
├── training/                      # Entrenamiento y experimentación
│   ├── KNN.py                     # Modelo KNN + funciones de preprocesamiento
│   ├── TREE.py                    # Árbol de Decisión + análisis de features
│   ├── 10_features.py             # Experimento con las 10 mejores variables
│   └── 15_features.py             # Experimento con las 15 mejores variables
│
├── model/                         # Modelos entrenados serializados
│   ├── modelo_knn_10.joblib
│   ├── modelo_tree_10.joblib
│   ├── modelo_knn_15.joblib
│   └── modelo_tree_15.joblib
│
├── tests/                         # CSVs con predicciones generadas
│   ├── predicciones_knn_10.csv
│   ├── predicciones_tree_10.csv
│   ├── predicciones_knn_15.csv
│   └── predicciones_tree_15.csv
│
└── requirements.txt
```

---

## ⚙️ Instalación

### 1. Clonar el repositorio
```bash
git clone https://github.com/tu_usuario/ProyectoFinal.git
cd ProyectoFinal
```

### 2. Crear y activar el entorno virtual
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Configurar credenciales de Kaggle
Este proyecto descarga el dataset automáticamente usando la API de Kaggle.

1. Entra a [kaggle.com](https://www.kaggle.com) → perfil → **Settings** → **API** → **Create New Token**
2. Se descargará un archivo `kaggle.json` con tus credenciales

```bash
# Linux / Mac
mkdir -p ~/.config/kaggle
mv ~/Descargas/kaggle.json ~/.config/kaggle/
chmod 600 ~/.config/kaggle/kaggle.json

# Windows
# Copia kaggle.json a: C:\Users\<TuUsuario>\.kaggle\kaggle.json
```

---

## 🚀 Uso

### Paso 1 — Descargar el dataset
```bash
python src/Download_dataset.py
```
Descarga el dataset Elliptic desde Kaggle y lo guarda en `data/`.

### Paso 2 — Entrenar los modelos
```bash
python training/10_features.py
python training/15_features.py
```
Entrena 4 modelos (KNN y Árbol con 10 y 15 features) y los guarda en `model/`.

### Paso 3 — Clasificar transacciones desconocidas
```bash
python src/classify_unknowns.py
```
Clasifica todas las transacciones `unknown` del dataset con cada modelo y guarda los resultados en `tests/`.

---

## 📊 Dataset

El dataset **Elliptic** contiene transacciones reales de Bitcoin anonimizadas, etiquetadas como:

| Clase | Significado |
|-------|-------------|
| `1` | Ilícito (lavado de dinero) |
| `2` | Lícito |
| `unknown` | Sin etiquetar |

Cada transacción tiene **165 características** que describen propiedades de la red y patrones temporales.

> Fuente: [Elliptic Data Set — Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

---

## 🤖 Modelos

| Modelo | Features | Precisión | Recall (ilícito) |
|--------|----------|-----------|-----------------|
| KNN (k=5) | 10 | 97% | 83% |
| Árbol de Decisión | 10 | 98% | 90% |
| KNN (k=5) | 15 | 97% | ~83% |
| Árbol de Decisión | 15 | 98% | ~90% |

Las 10 variables más importantes fueron identificadas mediante el análisis de `feature_importances_` del Árbol de Decisión en `TREE.py`.

---

## 🛠️ Tecnologías

- Python 3.12
- pandas, numpy
- scikit-learn (KNN, DecisionTree, StandardScaler)
- matplotlib
- joblib
- kagglehub
