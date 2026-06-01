import os
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
import joblib
from sklearn.metrics import classification_report
from KNN import cargar_datos, preprocesar_datos


def main():
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    FEAT_PATH  = os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_features.csv')
    CLASS_PATH = os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_classes.csv')

    df_feat, df_class = cargar_datos(FEAT_PATH, CLASS_PATH)

    if df_feat is not None:
        # Preprocesamiento completo — capturamos el scaler
        X_train_f, X_test_f, y_train, y_test, nombres, scaler = preprocesar_datos(df_feat, df_class)

        # Selección del TOP 10
        nombres_lista = list(nombres)
        top_10_ids = [54, 91, 68, 164, 60, 137, 17, 101, 3, 44]
        indices = [nombres_lista.index(i) for i in top_10_ids if i in nombres_lista]

        X_train_red = X_train_f[:, indices]
        X_test_red = X_test_f[:, indices]

        print(f"\n--- EXPERIMENTO: SISTEMA DE 10 VARIABLES ---")
        print(f"Variables seleccionadas: {top_10_ids}")

        ruta_model = os.path.join(raiz, 'model')
        os.makedirs(ruta_model, exist_ok=True)

        # Entrenamiento KNN k=5
        knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
        knn.fit(X_train_red, y_train)
        y_pred_knn = knn.predict(X_test_red)
        joblib.dump({'model': knn, 'scaler': scaler, 'features': top_10_ids}, os.path.join(ruta_model, 'modelo_knn_10.joblib'))

        # Entrenamiento Árbol
        tree = DecisionTreeClassifier(random_state=42, class_weight='balanced')
        tree.fit(X_train_red, y_train)
        y_pred_tree = tree.predict(X_test_red)
        joblib.dump({'model': tree, 'scaler': scaler, 'features': top_10_ids}, os.path.join(ruta_model, 'modelo_tree_10.joblib'))

        # Reportes
        print("\n[RESULTADOS KNN - 10 FEATURES]")
        print(classification_report(y_test, y_pred_knn))

        print("\n[RESULTADOS ÁRBOL - 10 FEATURES]")
        print(classification_report(y_test, y_pred_tree))

        print("Modelos guardados: modelo_knn_10.joblib y modelo_tree_10.joblib")

if __name__ == "__main__":
    main()
