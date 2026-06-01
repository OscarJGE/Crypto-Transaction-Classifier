from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report
import pandas as pd
import os
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from KNN import cargar_datos, preprocesar_datos

def entrenar_evaluar_arbol(X_train, X_test, y_train, y_test):
    """Entrena un Árbol de Decisión y muestra sus resultados."""
    print("\nIniciando entrenamiento de Árbol de Decisión...")
    
    # Usamos class_weight='balanced' para ayudar con el desbalance de clases
    arbol = DecisionTreeClassifier(random_state=42, class_weight='balanced')
    arbol.fit(X_train, y_train)
    
    print("Realizando predicciones con el Árbol...")
    y_pred = arbol.predict(X_test)
    
    print("\n" + "="*30)
    print("RESULTADOS: ÁRBOL DE DECISIÓN")
    print("="*30)
    print(classification_report(y_test, y_pred))
    return arbol

def main():
    # --- Configuración de rutas para el dataset de Bitcoin ---
    raiz = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    FEAT_PATH  = os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_features.csv')
    CLASS_PATH = os.path.join(raiz, 'data', 'elliptic_bitcoin_dataset', 'elliptic_bitcoin_dataset', 'elliptic_txs_classes.csv')

    # Carga de archivos desde el disco a la RAM
    df_feat, df_class = cargar_datos(FEAT_PATH, CLASS_PATH)
    
    if df_feat is not None:
        # 5 valores incluimos 'nombres_columnas' para el análisis
        X_train, X_test, y_train, y_test, nombres_columnas, _ = preprocesar_datos(df_feat, df_class)
        
        print(f"Dataset listo. Entrenamiento: {X_train.shape[0]} muestras.")
        
        # Ejecutar Árbol de Decisión 
        modelo_arbol = entrenar_evaluar_arbol(X_train, X_test, y_train, y_test)
        
        # Analizar importancia de características
        # Usamos 'nombres_columnas'
        features_clave = analizar_importancia_caracteristicas(modelo_arbol, nombres_columnas, n_top=15)
        
        print(f"\nLas 15 variables clave son: {features_clave}")
        print("\nComparativa lista. El Árbol suele superar el Recall del KNN en la clase 1.")

import matplotlib.pyplot as plt
import numpy as np

def analizar_importancia_caracteristicas(modelo, nombres, n_top=15):
    """Calcula y grafica las características más influyentes del modelo."""
    importancias = modelo.feature_importances_
    indices = np.argsort(importancias)[::-1]
    
    # Tomamos solo las n mejores
    top_indices = indices[:n_top]
    top_importancias = importancias[top_indices]
    top_nombres = [nombres[i] for i in top_indices]

    print("\n--- Top Características más importantes ---")
    for i in range(n_top):
        print(f"{i+1}. {top_nombres[i]}: {top_importancias[i]:.4f}")

    # Graficar
    plt.figure(figsize=(10, 6))
    plt.title(f"Top {n_top} Características para Detectar Lavado")
    plt.barh(range(n_top), top_importancias, align='center', color='skyblue')
    plt.yticks(range(n_top), top_nombres)
    plt.gca().invert_yaxis()
    plt.xlabel("Puntaje de Importancia")
    plt.tight_layout()
    plt.show()

    return top_nombres

if __name__ == "__main__":
    main()

    