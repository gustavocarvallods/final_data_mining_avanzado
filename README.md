# Data Mining Avanzado 2026 - Pipeline de ML

Repositorio del trabajo práctico integrador de la materia **Data Mining Avanzado 2026** (Universidad Austral). Agrupa las mini-prácticas de los Ejercicios 1 a 9, las funciones reutilizables en `src/toolkit.py` y el proyecto integrador del Ejercicio 10 aplicado a **Adult Income** (clasificación) y **Ames House Prices** (regresión).

## Estructura del proyecto

```text
.
├── data/               # Datasets descargados localmente (ej. Telco Churn) y procesados
├── notebooks/          # Notebooks de cada ejercicio y del proyecto integrador
├── reports/            # Gráficos, tablas de resultados y entregables finales
├── src/                # Código fuente reutilizable
│   ├── __init__.py
│   └── toolkit.py      # Funciones compartidas del pipeline
├── .gitignore
├── .python-version     # Versión de Python utilizada (3.12)
├── requirements.txt    # Dependencias del entorno (fijar versiones al cierre)
└── README.md
```

## División del equipo y archivos asignados

| Integrante | Ejercicios | Funciones en `src/toolkit.py` | Notebooks sugeridos en `notebooks/` |
| --- | --- | --- | --- |
| **Integrante 1**: _Gustavo Carvallo_ | Ej. 4, Ej. 7 y Ej. 10 (Ames House Prices) | `evaluate_model()`, `explain_model()` | `04_ej4_slt_validacion.ipynb`, `07_ej7_ensambles.ipynb`, `10b_ej10_ames_house_prices.ipynb` |
| **Integrante 2** | Ej. 1, Ej. 2 y Ej. 10 (Adult Income + opc. DL) | `plot_learning_curves()` | `01_ej1_redes_neuronales.ipynb`, `02_ej2_arquitecturas_profundas.ipynb`, `10a_ej10_adult_income.ipynb` |
| **Integrante 3** | Ej. 3, Ej. 5, Ej. 6 + cierre de docs/deps | `explore_2d()`, `profile_clusters()` | `03_ej3_svm.ipynb`, `05_ej5_reduccion_dim.ipynb`, `06_ej6_clustering.ipynb` |
| **Integrante 4** | Ej. 8, Ej. 9 + tabla comparativa Ej. 10 y cierre PDF | *(reutiliza `evaluate_model()`)* | `08_ej8_algoritmos_geneticos.ipynb`, `09_ej9_supervivencia.ipynb` |

## Instalación

El proyecto utiliza **Python 3.12** (fijado en `.python-version`).

1. Crear y activar el entorno virtual con Python 3.12:

```bash
# Con python3.12 estándar
python3.12 -m venv .venv
source .venv/bin/activate  # En Windows: .venv\Scripts\activate

# Alternativa con uv (lee automáticamente .python-version)
uv venv .venv
source .venv/bin/activate
```

2. Instalar las dependencias:

```bash
pip install -r requirements.txt
# O con uv: uv pip install -r requirements.txt
```

## Ejecución e imports desde notebooks

Lanzar Jupyter siempre desde la **raíz del repositorio**:

```bash
jupyter notebook
```

Si tu entorno ejecuta los notebooks con `notebooks/` como directorio de trabajo, agregá este bloque en la primera celda antes de importar `src.toolkit`:

```python
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.toolkit import evaluate_model, explain_model, plot_learning_curves
```

## Convenciones de trabajo en equipo

- **Reproducibilidad**: usar siempre `random_state=42` (`DEFAULT_RANDOM_STATE` en `src/toolkit.py`) en particiones, modelos, permutaciones y algoritmos evolutivos.
- **Contratos de `src/toolkit.py`**: respetar las firmas y los tipos de retorno definidos en `src/toolkit.py` para no romper notebooks de otros integrantes.
- **Comentarios propios**: documentar las decisiones técnicas del código con criterio propio (evitar código sin comentarios explicativos).
- **Datasets en `data/`**: la mayoría se descargan desde `scikit-learn`, `seaborn` o `ucimlrepo`. Los archivos locales (como el CSV de *Telco Customer Churn* del Ej. 9) se guardan en `data/` sin modificar el original.
- **Salidas en `reports/`**: nombrar gráficos y tablas con prefijo del ejercicio (por ejemplo, `ej04_leakage.png`, `ej10_ames_comparativa.csv`) o agrupar en `reports/figures/` y `reports/tables/`.
- **Flujo en Git**: trabajar cada ejercicio o función en una rama propia (por ejemplo, `ej4-evaluate-model`) y hacer PR hacia `main` para evitar conflictos en `src/toolkit.py`.

> **Nota para el cierre (Integrante 3):** completar esta documentación con los pasos finales para ejecutar el pipeline del Ej. 10 sobre un dataset nuevo y congelar las versiones exactas de librerías en `requirements.txt`.
