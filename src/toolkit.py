"""Funciones reutilizables del pipeline de Machine Learning.

Cada integrante debe implementar las funciones correspondientes a sus ejercicios.

Importante: 
- Respetar el contrato de la funcion, es decir respetar los argumentos
que recibe, el tipo de estos, al igual que el tipo de retorno (lo que devuelve), ya
que estas funciones seran reutilizadas en varios lugares.
- No modifique funciones ya implementadas por otro integrante
- Documente su codigo con docstrings, la documentacion inicial es una referencia, modifiquela 
si lo considera necesario, sin romper el contrato de la funcion.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import is_classifier, is_regressor
from sklearn.inspection import permutation_importance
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
        Semilla a usar para las particiones de CV (default: 42).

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
    top_n=None,
    title=None,
):
    """Calcula la importancia de cada variable por permutacion y genera un grafico de barras ordenado.

    Se mezclan al azar los valores de cada variable (columna) por separado, esto rompe la relacion
    entre esa variable y el target (valor a predecir), luego evalua cuanto empeoro el desempeño del 
    modelo, si empeoro mucho significa que esa variable era importante para el modelo.

    Responsable: Integrante 1 (Ej. 7 y Ej. 10).

    Parametros
    ----------
    model : estimator o Pipeline
        Estimador o Pipeline de scikit-learn.
    X_test : array-like o pandas.DataFrame
        Variables predictoras del conjunto de prueba.
    y_test : array-like o pandas.Series
        Variable objetivo del conjunto de prueba.
    scoring : str, opcional
        Metrica a usar para medir la caida del desempeño. Por default
        usa `R2` si el modelo es de regresion o `accuracy` si es de clasificacion.
        Acepta alias como "rmse", "mae" y "auc".
    n_repeats : int, opcional
        Cantidad de permutaciones aleatorias que hace por variable (default: 10)
    random_state : int, opcional
        Semilla a usar para las permutaciones (default: 42).
    top_n : int, opcional
        Cantidad maxima de variables a graficar, por default grafica todas.
        La tabla devuelta siempre tiene todas las variables.
    title : str, opcional
        Titulo para el grafico.

    Devuelve
    --------
    tuple[matplotlib.figure.Figure, pandas.DataFrame]
        - `fig`: grafico de barras horizontales ordenado de mayor a menor importancia de variables.
        - `importances_df`: tabla ordenada de mayor a menor, con el nombre de la variable ("feature"),
            la media ("importance_mean") y el desvio estandar ("importance_std") de la importancia de la variable. 
          `["feature", "importance_mean", "importance_std"]`.
    """

    # Calculamos la metrica que se usara para medir la caida del desempeño.
    if scoring is None:
        # Clasificador, predice una etiqueta, scoring por default: "accuracy"
        if is_classifier(model):
            resolved_scoring = "accuracy"
        # Regresor, predice un numero, scoring por default: "r2"
        elif is_regressor(model):
            resolved_scoring = "r2"
        # Si el modelo no es un clasificador ni un regresor, tiramos un error.
        else:
            raise ValueError(
                "El modelo dado no es un clasificador ni un regresor de scikit-learn."
            )
    else:
        # Se normaliza el nombre de la metrica si esta definida en _SCORING_ALIASES, si no, se usa el nombre original
        resolved_scoring = _SCORING_ALIASES.get(scoring, scoring) if isinstance(scoring, str) else scoring

    # Aca simplemente buscamos los nombres de las columnas para que la tabla y el grafico sean mas legibles.
    if hasattr(X_test, "columns"):
        # Si X_test es un dataframe de Pandas usamos directamente el nombre de sus columnas.
        feature_names = list(X_test.columns)
    elif hasattr(model, "feature_names_in_"):
        # Si X_test no es un dataframe de Pandas, buscamos los nombres de las columnas en el propio modelo.
        feature_names = list(model.feature_names_in_)
    else:
        # Caso contrario, asignamos nombres genericos del tipo `feature_{i}`
        feature_names = [f"feature_{i}" for i in range(np.asarray(X_test).shape[1])]

    # Usamos la funcion permutation_importance para calcular la importancia de cada variable
    # por permutacion.
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring=resolved_scoring,
        n_repeats=n_repeats,
        random_state=random_state,
    )

    # Construimos el dataframe de variables ordenado por importancia promedio descendente, 
    # de mayor a menor importancia.
    importances_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": perm.importances_mean, # Importancia media 
                "importance_std": perm.importances_std, # Desvio estandar de la importancia
            }
        )
        .sort_values("importance_mean", ascending=False) # Lo ordenamos
        .reset_index(drop=True) # Como ordenamos las filas, tambien le pedimos que resete los indices con el nuevo orden
    )

    # Si el usuario paso el parametro top_n, solamente tomamos las primeras n filas para el grafico
    plot_df = importances_df.head(top_n) if top_n is not None else importances_df

    # `barh` dibuja desde abajo hacia arriba, es decir la variable mas importante estaria abajo,
    # por ello invertimos el orden para que dibuje la variable mas importante arriba.
    plot_df = plot_df.iloc[::-1]

    # Calculamos de forma automatica el alto del grafico segun la cantidad de variables a graficar.
    # Minimo 4 y sumamos 0.45 por cada variable y agregamos un 1.5 mas para el titulo.
    fig_height = max(4.0, 0.45 * len(plot_df) + 1.5)
    fig, ax = plt.subplots(figsize=(8.0, fig_height))

    # Graficamos las barras horizontales usando ax.barh
    ax.barh(
        plot_df["feature"], # eje y
        plot_df["importance_mean"], # eje x
        xerr=plot_df["importance_std"], # desvio estandar como una linea horizontal (mas menos 1 desvio)
        capsize=3, # rayas verticales en los extremos de la linea del desvio estandar
        color="#2b6cb0", # azul
        alpha=0.9, # transparencia
    )

    # Graficamos una linea de referencia en 0, todos los valores cercanos
    # o menores a el, indican que al permutar esas variables el modelo NO
    # empeoro su desempeño.
    ax.axvline(
        0.0, # en 0
        color="#4a5568", # gris 
        linestyle="--", 
        linewidth=1.0
    )

    # Setea los labels de los ejes y el titulo del grafico.
    metric_label = scoring if isinstance(scoring, str) else resolved_scoring
    ax.set_xlabel(f"Caida media del desempeno al permutar ({metric_label})")
    ax.set_ylabel("Variable")
    ax.set_title(title or "Importancia de variables por permutacion")

    ax.grid(axis="x", linestyle="--", alpha=0.35) # agrega lineas verticales de referencia
    fig.tight_layout() # ajusta automaticamente los margenes para que nada haga overlap o quede cortado

    # Devuelve el grafico y la tabla ordenada.
    return fig, importances_df
