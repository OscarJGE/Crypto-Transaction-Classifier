import os
import pandas as pd
import joblib

def main():
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ruta_model = os.path.join(raiz, 'model')
    ruta_tests = os.path.join(raiz, 'tests')
    os.makedirs(ruta_tests, exist_ok=True)

    # Cargar datos
    print("Buscando transacciones desconocidas...")
    df_feat = pd.read_csv(os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_features.csv'), header=None)
    df_class = pd.read_csv(os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_classes.csv'))
    df_combined = pd.merge(df_feat, df_class, left_on=0, right_on='txId')
    df_unknowns = df_combined[df_combined['class'] == 'unknown'].copy()

    # Lista de modelos a clasificar
    modelos = [
        ('modelo_knn_10.joblib',  'predicciones_knn_10.csv'),
        ('modelo_tree_10.joblib', 'predicciones_tree_10.csv'),
        ('modelo_knn_15.joblib',  'predicciones_knn_15.csv'),
        ('modelo_tree_15.joblib', 'predicciones_tree_15.csv'),
    ]

    for archivo_modelo, archivo_csv in modelos:
        print(f"\nCargando {archivo_modelo}...")
        brain = joblib.load(os.path.join(ruta_model, archivo_modelo))
        model   = brain['model']
        scaler  = brain['scaler']
        features = brain['features']

        # Escalar todas las columnas primero, luego seleccionar las features
        X_unknowns_all = df_unknowns.drop(columns=[0, 1, 'txId', 'class'])
        X_unknowns_scaled_all = scaler.transform(X_unknowns_all)

        # Filtrar solo las columnas del modelo
        nombres_lista = list(X_unknowns_all.columns)
        indices = [nombres_lista.index(f) for f in features if f in nombres_lista]
        X_unknowns_scaled = X_unknowns_scaled_all[:, indices]

        print(f"Clasificando {len(df_unknowns)} transacciones...")
        predictions = model.predict(X_unknowns_scaled)

        df_result = df_unknowns[['txId']].copy()
        df_result['predicted_label'] = pd.Series(predictions).map({1: 'Ilícito', 0: 'Lícito'}).values

        print("Resumen:")
        print(df_result['predicted_label'].value_counts())

        ruta_csv = os.path.join(ruta_tests, archivo_csv)
        df_result.to_csv(ruta_csv, index=False)
        print(f"Guardado en: {ruta_csv}")

if __name__ == "__main__":
    main()