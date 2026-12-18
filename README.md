# Modelado predictivo del abandono de cuentas pasivas en banca minorista

Marco longitudinal de aprendizaje automático, interpretabilidad SHAP e inteligencia artificial generativa para anticipar el abandono de clientes con productos pasivos (cuentas de ahorro, cuentas de cheques y certificados de depósito) con un horizonte de 90 días.

> **Confidencialidad.** Los datos de clientes están protegidos por el secreto bancario y **no se publican** en este repositorio. El código se comparte sin salidas ni registros que permitan identificar a personas o a la institución.

## Resumen del estudio

| Elemento | Detalle |
|---|---|
| Diseño | Cuantitativo, no experimental, longitudinal y retrospectivo |
| Muestra | 9,296 clientes (muestreo aleatorio simple sobre 288,879 elegibles) · 208,409 observaciones cliente-mes |
| Partición | Entrenamiento y validación cruzada con cohortes de 2024 · prueba fuera de tiempo en septiembre de 2025 (7,489 clientes, 303 abandonos) |
| Validación | `StratifiedGroupKFold` de cinco pliegues agrupado por cliente |
| Torneo | 20 configuraciones de Random Forest, Gradient Boosting, XGBoost, LightGBM y regresión logística regularizada |
| Modelo seleccionado | Random Forest (M003), umbral 0.390 fijado en desarrollo |
| Desempeño en prueba | Sensibilidad 0.970 · ROC-AUC 0.903 · MCC 0.371 · Brier calibrado 0.034 |
| Interpretabilidad | Valores SHAP globales y por cliente (2,000 clientes de la prueba) |
| IA generativa | Piloto con Amazon Bedrock (Amazon Nova Micro), con supervisión humana |

## Estructura sugerida

```
├── notebooks/        # Cuadernos de Google Colab sin salidas
├── src/              # Funciones de preparación, modelado y evaluación
├── sql/              # Consultas de extracción (sin credenciales ni nombres de tablas sensibles)
├── docs/             # Diccionario de variables y notas metodológicas
└── README.md
```

## Reproducibilidad

- **Entorno:** Google Colab, Python 3.10.
- **Bibliotecas:** pandas 3.0.5 · scikit-learn 1.9.0 · xgboost 3.4.1.1 · lightgbm 4.6.0 · shap (versión por completar).
- **Semilla determinista:** `2026` en `DataFrame.sample`, `StratifiedGroupKFold`, `random_state` de los estimadores y `numpy.random.default_rng`.
- **Control de fuga de datos:** cada predictor usa solo información anterior a la fecha de corte; la imputación y la codificación se ajustan dentro del pipeline con los datos de entrenamiento.
- **Calibración:** Platt (sigmoide) ajustada en desarrollo y aplicada sin cambios a la prueba.

## Gobernanza propuesta

- Índice de estabilidad poblacional (PSI) mensual: ≥ 0.10 revisión preventiva; ≥ 0.25 revisión crítica.
- Brier > 0.050 con discriminación estable: evaluar recalibración.
- Caída de sensibilidad > 5 puntos porcentuales junto con PSI ≥ 0.25 o deterioro sostenido de la discriminación: evaluar reentrenamiento.

## Uso del código

El código requiere un conjunto de datos con la misma estructura cliente-mes descrita en `docs/`. Sin acceso a los datos originales, los cuadernos sirven como referencia metodológica del flujo completo.
