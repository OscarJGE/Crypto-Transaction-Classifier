import kagglehub
import shutil
import os

# Ruta de este script (src/) y subir un nivel para llegar a la raíz del proyecto
raiz_proyecto = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Carpeta destino: data/elliptic_bitcoin_dataset/
ruta_data = os.path.join(raiz_proyecto, "data", "elliptic_bitcoin_dataset")
os.makedirs(ruta_data, exist_ok=True)  # La crea si no existe

print(f"Los archivos se guardarán en: {ruta_data}")

# Descargar el dataset
print("Descargando desde Kaggle... (esto puede tardar un poco)")
ruta_cache = kagglehub.dataset_download("ellipticco/elliptic-data-set")

# Mover los archivos del caché a data/
archivos = os.listdir(ruta_cache)

for archivo in archivos:
    ruta_origen = os.path.join(ruta_cache, archivo)
    ruta_destino = os.path.join(ruta_data, archivo)

    if not os.path.exists(ruta_destino):
        shutil.move(ruta_origen, ruta_destino)
        print(f"Archivo movido: {archivo}")
    else:
        print(f"El archivo {archivo} ya está en tu carpeta local.")

print("¡Descarga y movimiento completados!")