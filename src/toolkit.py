"""Funciones reutilizables del pipeline de Machine Learning (DMA 2026).

Cada integrante implementa las funciones correspondientes a sus ejercicios
respetando las firmas y los tipos de retorno definidos aca, para que los
notebooks de los Ej. 1-9 y los pipelines integradores del Ej. 10 puedan
importarlas sin romper compatibilidad.
"""

DEFAULT_RANDOM_STATE = 42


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
    """Evalua un modelo con k-fold cross-validation y resume media y desvio.

    Soporta tanto clasificacion (usa StratifiedKFold y por defecto calcula
    accuracy, f1 y roc_auc) como regresion (usa KFold y por defecto calcula
    rmse, mae y r2).
    Responsable: Integrante 1 (Ej. 4, reutilizada en Ej. 7, Ej. 8 y Ej. 10).

    Parametros
    ----------
    model : estimator o Pipeline
        Estimador o Pipeline de scikit-learn a evaluar.
    X : array-like o pandas.DataFrame
        Matriz de variables predictoras.
    y : array-like o pandas.Series
        Variable objetivo.
    metrics : list[str] o dict, opcional
        Metricas a calcular con `cross_validate`. Si es None, selecciona un
        conjunto estandar segun si la tarea es clasificacion o regresion.
    k : int, opcional
        Numero de folds para validacion cruzada (default: 5).
    random_state : int, opcional
        Semilla fija para las particiones de CV (default: 42).

    Devuelve
    --------
    pandas.DataFrame
        Tabla indexada por nombre de metrica con columnas `["mean", "std"]`.
        Ejemplo de acceso: `resultados.loc["accuracy", "mean"]`.
    """
    raise NotImplementedError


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
