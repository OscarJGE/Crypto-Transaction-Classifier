import pandas as pd
import os
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
from KNN import cargar_datos, preprocesar_datos

def evaluar_modelo(nombre, modelo, X_train, X_test, y_train, y_test):
    print(f"\n--- Entrenando {nombre} ---")
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    print(f"Resultados de {nombre}:")
    print(classification_report(y_test, y_pred))
    return modelo

def main():
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    FEAT_PATH  = os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_features.csv')
    CLASS_PATH = os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_classes.csv')

    df_feat, df_class = cargar_datos(FEAT_PATH, CLASS_PATH)

    if df_feat is not None:
        # Capturamos el scaler
        X_train_full, X_test_full, y_train, y_test, nombres, scaler = preprocesar_datos(df_feat, df_class)

        nombres_lista = list(nombres)
        top_15_ids = [54, 91, 68, 164, 60, 137, 17, 101, 3, 44, 80, 4, 18, 81, 24]
        indices_interes = [nombres_lista.index(i) for i in top_15_ids if i in nombres_lista]

        X_train_red = X_train_full[:, indices_interes]
        X_test_red = X_test_full[:, indices_interes]

        print(f"Sistema reducido: Usando {X_train_red.shape[1]} características.")

        ruta_model = os.path.join(raiz, 'model')
        os.makedirs(ruta_model, exist_ok=True)

        # Modelo KNN
        knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        knn = evaluar_modelo("K-Nearest Neighbors", knn, X_train_red, X_test_red, y_train, y_test)
        joblib.dump({'model': knn, 'scaler': scaler, 'features': top_15_ids}, os.path.join(ruta_model, 'modelo_knn_15.joblib'))

        # Modelo Árbol de Decisión
        tree = DecisionTreeClassifier(random_state=42, class_weight='balanced')
        tree = evaluar_modelo("Árbol de Decisión", tree, X_train_red, X_test_red, y_train, y_test)
        joblib.dump({'model': tree, 'scaler': scaler, 'features': top_15_ids}, os.path.join(ruta_model, 'modelo_tree_15.joblib'))

        print("Modelos guardados: modelo_knn_15.joblib y modelo_tree_15.joblib")

if __name__ == "__main__":
    main()
