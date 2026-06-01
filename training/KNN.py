import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix

def cargar_datos(feat_path, class_path):
    """Carga los archivos CSV desde el disco a la RAM."""
    if not os.path.exists(feat_path) or not os.path.exists(class_path):
        print(f"Error: No se encontraron los archivos en {feat_path} o {class_path}.")
        return None, None

    print("Cargando archivos en la RAM...")
    df_feat = pd.read_csv(feat_path, header=None)
    df_class = pd.read_csv(class_path)
    return df_feat, df_class

def preprocesar_datos(df_feat, df_class):
    """Limpia, une, escala y divide los datos para el modelo."""
    # 1. Unir los DataFrames usando 'txId' como clave
    df_combined = pd.merge(df_feat, df_class, left_on=0, right_on='txId')

    # 2. Filtrar 'unknown' y mapear clases
    df_labeled = df_combined[df_combined['class'] != 'unknown'].copy()
    df_labeled['class'] = df_labeled['class'].map({'1': 1, '2': 0})

    # 3. Separar X y Y
    X = df_labeled.drop(columns=[0, 1, 'txId', 'class'])
    nombres_columnas = X.columns
    y = df_labeled['class']

    # 4. Escalamiento
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 5. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Devolvemos 6 valores incluyendo el scaler
    return X_train, X_test, y_train, y_test, nombres_columnas, scaler

def entrenar_evaluar_knn(X_train, X_test, y_train, y_test, k=5):
    """Entrena el modelo KNN y muestra las métricas de rendimiento."""
    print(f"Iniciando entrenamiento de KNN con k={k}...")

    knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
    knn.fit(X_train, y_train)

    print("Realizando predicciones...")
    y_pred = knn.predict(X_test)

    print("\n" + "="*30)
    print("RESULTADOS DEL MODELO KNN")
    print("="*30)
    print(classification_report(y_test, y_pred))
    return knn

def main():
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    FEAT_PATH  = os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_features.csv')
    CLASS_PATH = os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_classes.csv')

    df_feat, df_class = cargar_datos(FEAT_PATH, CLASS_PATH)

    if df_feat is not None:
        X_train, X_test, y_train, y_test, _, _ = preprocesar_datos(df_feat, df_class)

        print(f"Dataset listo. Entrenamiento: {X_train.shape[0]} muestras.")

        modelo_final = entrenar_evaluar_knn(X_train, X_test, y_train, y_test, k=5)
        print("\nProceso finalizado con éxito.")

if __name__ == "__main__":
    main()
