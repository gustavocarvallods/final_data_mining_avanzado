"""Funciones reutilizables del pipeline de Machine Learning (DMA 2026).

Cada integrante implementa las funciones correspondientes a sus ejercicios
respetando las firmas y los tipos de retorno definidos aca, para que los
notebooks de los Ej. 1-9 y los pipelines integradores del Ej. 10 puedan
importarlas sin romper compatibilidad.
"""

import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

DEFAULT_RANDOM_STATE = 42

# Diccionario de metricas, mapea el nombre corto de una metrica al nombre 
# interno que usa scikit-learn, ej: "rmse" -> "neg_root_mean_squared_error"
_SCORING_ALIASES = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": "neg_mean_squared_error",
    "auc": "roc_auc",
}


def plot_learning_curves(
    model,
    X,
    y,
    cv=5,
    scoring=None,
    random_state=DEFAULT_RANDOM_STATE,
):
    """Grafica curvas de aprendizaje (train y validacion) para un modelo.

    Usa `sklearn.model_selection.learning_curve` para evaluar como evoluciona
    el desempeno a medida que crece el tamano del conjunto de entrenamiento.
    Responsable: Integrante 2 (Ej. 1 y Ej. 10).

    Parametros
    ----------
    model : estimator o Pipeline
        Modelo compatible con scikit-learn (puede incluir preprocesamiento).
    X : array-like o pandas.DataFrame
        Matriz de variables predictoras.
    y : array-like o pandas.Series
        Variable objetivo (clasificacion o regresion).
    cv : int o CV splitter, opcional
        Cantidad de folds o esquema de validacion cruzada (default: 5).
    scoring : str o callable, opcional
        Metrica de scikit-learn a graficar; si es None usa el score por defecto
        del estimador.
    random_state : int, opcional
        Semilla para reproducibilidad al particionar los datos (default: 42).

    Devuelve
    --------
    matplotlib.figure.Figure
        Figura con las curvas de entrenamiento y validacion.
    """
    raise NotImplementedError


def evaluate_model(
    model,
    X,
    y,
    metrics=None,
    k=5,
    random_state=DEFAULT_RANDOM_STATE,
):
    """Evalua un modelo con k-fold cross-validation devolviendo la media y el
    desvio para cada metrica.

    Soporta tanto modelos de clasificacion (predecir una etiqueta o categoria) 
    como modelos de regresion (predecir un numero continuo). Las metricas por
    defecto segun el tipo de modelo son:
    - Clasificacion: accuracy, f1 y roc_auc (metricas de cuantos aciertos)
    - Regresion: rmse, mae y r2 (metricas de que tan lejos estan los valores predichos)

    Responsable: Integrante 1 (Ej. 4).

    Parametros
    ----------
    model : estimator o Pipeline
        Estimador o Pipeline de scikit-learn a evaluar.
    X : array-like o pandas.DataFrame
        Variables predictoras.
    y : array-like o pandas.Series
        Variable objetivo.
    metrics : list[str] o dict, opcional
        Metricas a calcular. Si es None, selecciona un conjunto default
        segun el tipo de modelo.
    k : int, opcional
        Numero de folds para validacion cruzada (default: 5).
    random_state : int, opcional
        Semilla fija para las particiones de CV (default: 42).

    Devuelve
    --------
    pandas.DataFrame
        Tabla con el nombre de cada metrica y su media y desviacion estandar.
        Nota: las metricas de error como RMSE y MAE se devuelven en positivo.
        Ejemplo: `resultados.loc["accuracy", "mean"]`.
    """

    # Verifica si el modelo dado es un clasificador (predice etiqueta) o un regresor (predice un numero).
    if is_classifier(model):
        # En el caso que sea un clasificador, se estratifica, es decir que 
        # se conserva la proporcion de clases (o etiquetas) en cada una de las particiones.
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)

        # Se define el scoring por defecto segun si es binaria o no.
        # Tanto f1 como roc_auc estan pensadas para casos binarios (una sola clase positiva).
        # En caso de tener mas de 2 clases, se usa:
        # - f1_weighted: f1 por cada clase y luego lo promedia ponderandolo por clase. 
        # - roc_auc_ovr: AUC de cada clase contra todas las demas (one vs rest) y luego los promedia.
        is_binary = len(np.unique(y)) == 2
        default_scoring = (
            {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}
            if is_binary
            else {
                "accuracy": "accuracy",
                "f1_weighted": "f1_weighted",
                "roc_auc_ovr": "roc_auc_ovr",
            }
        )
    elif is_regressor(model):
        # En caso que sea un regresor no tenemos que estratificar, directamente
        # hacemos KFold con mezcla (shuffle)
        cv = KFold(n_splits=k, shuffle=True, random_state=random_state)

        # Se define el scoring por defecto para regresion
        default_scoring = {
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        }
    else:
        # Si el modelo no es un clasificador ni un regresor, tiramos un error.
        raise ValueError(
            "El modelo dado no es un clasificador ni un regresor de scikit-learn."
        )

    # Normalizamos `metrics` siempre a un diccionario {nombre_visible: scorer_sklearn}
    if metrics is None:
        # Si no se le pasa metrics a la funcion, usamos las metricas por default
        scoring = default_scoring
    elif isinstance(metrics, dict):
        # Si se le pasa metrics lo usamos. Como es un diccionario respetamos los nombres
        # elegidos por el usuario.
        # Tambien se normaliza el nombre de la metrica, si esta definida en _SCORING_ALIASES,
        # de lo contrario usa el mismo nombre dado.
        scoring = {
            name: _SCORING_ALIASES.get(scorer, scorer)
            for name, scorer in metrics.items()
        }
    else:
        # Si se le pasa metrics como una lista o string, lo convertimos a un diccionario.
        metric_list = [metrics] if isinstance(metrics, str) else list(metrics)
        scoring = {}
        for m in metric_list:
            # De igual manera normaliza el nombre de la metrica
            scorer = _SCORING_ALIASES.get(m, m)
            # En el caso que el usuario pase el nombre de la metrica en negativo 
            # (ejemplo neg_root_mean_squared_error), le sacamos el prefijo "neg_" 
            # porque al final le invertimos el signo.
            display_name = m[4:] if isinstance(m, str) and m.startswith("neg_") else m
            scoring[display_name] = scorer

    # Usamos la funcion cross_validate para evaluar el modelo con cross validation 
    # segun las metricas dadas en scoring y devolvemos los resultados.
    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False, # No nos interesa los scores de entrenamiento
    )

    rows = []
    # Iteramos cada item de las metricas (scoring) y por cada una de ellas devolvemos 
    # la media y el desvio estandar.
    for name, scorer in scoring.items():
        # cross_validate devuelve un diccionario donde cada clave (segun el nombre del scoring dado) 
        # tiene un array con los K (cantidad de folds) resultados. 
        fold_scores = cv_results[f"test_{name}"]
        # Como scikit-learn devuelve metricas de error en negativo ("mas alto = mejor"),
        # le invertimos el signo para devolver errores positivos.
        if isinstance(scorer, str) and scorer.startswith("neg_"):
            fold_scores = -fold_scores

        # Finalmente le calculamos la media y el desvio estandar a los resultados de cada fold.
        rows.append(
            {
                "metric": name,
                "mean": float(np.mean(fold_scores)),
                "std": float(np.std(fold_scores)),
            }
        )

    # Convertimos el resultado en un dataframe de pandas y lo devolvemos, lo indexamos
    # por el nombre de la metrica para facilitar la lectura de la tabla.
    return pd.DataFrame(rows).set_index("metric")


def explore_2d(X, labels=None, random_state=DEFAULT_RANDOM_STATE):
    """Proyecta X a 2D con PCA, Kernel PCA (RBF) y t-SNE en tres graficos.

    Muestra los tres graficos uno al lado del otro, coloreando los puntos por
    etiqueta si se pasa `labels`.
    Responsable: Integrante 3 (Ej. 5 y opcional en Ej. 10).

    Parametros
    ----------
    X : array-like o pandas.DataFrame
        Matriz de variables numericas a proyectar.
    labels : array-like o pandas.Series, opcional
        Etiquetas de clase o cluster para colorear los puntos (default: None).
    random_state : int, opcional
        Semilla fija para t-SNE y pasos aleatorios (default: 42).

    Devuelve
    --------
    tuple[matplotlib.figure.Figure, dict]
        - `fig`: figura con los tres subplots (PCA, Kernel PCA RBF y t-SNE).
        - `info`: diccionario con las proyecciones 2D (`"pca"`, `"kpca"`,
          `"tsne"`) y `"pca_explained_variance_ratio"`.
    """
    raise NotImplementedError


def profile_clusters(X, labels, X_scaled=None):
    """Construye el perfil descriptivo de cada cluster y su calidad global.

    Pensada para recibir la tabla original sin escalar (`X`) de modo que los
    promedios por grupo sean interpretables en unidades de negocio.
    Responsable: Integrante 3 (Ej. 6).

    Parametros
    ----------
    X : pandas.DataFrame
        Datos originales (sin escalar) con las variables a perfilar.
    labels : array-like o pandas.Series
        Etiqueta de cluster asignada a cada observacion.
    X_scaled : array-like o pandas.DataFrame, opcional
        Version escalada de `X` para calcular el coeficiente de silueta en el
        mismo espacio usado por el clustering. Si es None, se calcula sobre `X`.

    Devuelve
    --------
    dict
        Diccionario con tres claves:
        - `"summary"`: pandas.DataFrame con una fila por cluster, cantidad de
          observaciones y promedio de cada variable.
        - `"pct_diff"`: pandas.DataFrame con el desvio porcentual de cada
          promedio respecto del promedio general (por ejemplo, +40%).
        - `"silhouette"`: float con el coeficiente de silueta global.
    """
    raise NotImplementedError


def explain_model(
    model,
    X_test,
    y_test,
    scoring=None,
    n_repeats=10,
    random_state=DEFAULT_RANDOM_STATE,
):
    """Calcula importancia por permutacion y genera un grafico de barras ordenado.

    Funciona con modelos sueltos o con objetos `Pipeline` (en cuyo caso mide la
    importancia sobre las variables de entrada originales de `X_test`).
    Responsable: Integrante 1 (Ej. 7 y Ej. 10).

    Parametros
    ----------
    model : estimator o Pipeline
        Modelo ya entrenado compatible con scikit-learn.
    X_test : array-like o pandas.DataFrame
        Variables predictoras del conjunto de prueba.
    y_test : array-like o pandas.Series
        Valores reales de la variable objetivo en prueba.
    scoring : str o callable, opcional
        Metrica usada para medir la caida de desempeno al permutar cada
        variable; si es None usa el score por defecto del modelo.
    n_repeats : int, opcional
        Cantidad de repeticiones por variable en `permutation_importance`
        (default: 10).
    random_state : int, opcional
        Semilla fija para las permutaciones (default: 42).

    Devuelve
    --------
    tuple[matplotlib.figure.Figure, pandas.DataFrame]
        - `fig`: grafico de barras horizontales ordenado por importancia media.
        - `importances_df`: tabla ordenada con columnas
          `["feature", "importance_mean", "importance_std"]`.
    """
    raise NotImplementedError
