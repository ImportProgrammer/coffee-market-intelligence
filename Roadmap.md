# Roadmap — Reto Técnico NTT Data · High Garden Coffee

**Plazo:** 2 días · **Autor:** Juan Manuel Gómez Cárdenas

---

## Objetivo

Entregar una solución de analítica avanzada sobre el dataset de consumo doméstico de café que combine análisis exploratorio, modelos de machine learning (clustering + forecasting) y una capa de IA generativa con Claude API, accesible a través de un dashboard en Streamlit y respaldada por una presentación ejecutiva.

---

## Principios rectores

1. **Decisiones basadas en datos** — cada elección técnica se justifica con métricas o análisis.
2. **Supuestos explícitos** — toda ambigüedad se documenta como supuesto razonado.
3. **Modelos simples y explicables** — con series de 30 puntos, la simplicidad es fortaleza.
4. **Pragmatismo** — se prioriza lo que aporta más valor por hora invertida.

---

## Día 1

### Bloque 1 · Setup del proyecto (30 min)

- [x] Estructura de carpetas (`data/`, `notebooks/`, `src/`, `app/`, `reports/`)
- [x] `uv init` + dependencias
- [x] `.gitignore` + `.env.example`
- [x] Dataset en `data/raw/`
- [x] Módulo base `src/data.py` (carga, wide→long, validaciones)

### Bloque 2 · EDA con storytelling (4 h)

**Notebook:** `notebooks/01_eda.ipynb`

- [x] Carga y validación del dataset (55 países × 33 columnas)
- [x] Investigación de unidad de medida (cross-referencia con datos ICO de Brasil)
- [x] Transformación wide → long
- [x] Verificación de `Total_domestic_consumption` vs suma real (resultado: coinciden exactamente)
- [x] Tratamiento de ceros (clasificación por severidad: <5, 5-20, >20)
- [x] Evolución global del consumo (1990-2020)
- [x] Ranking de consumidores (top 10 + escala logarítmica)
- [x] CAGR por país
- [x] Análisis por tipo de café
- [x] Índice Herfindahl-Hirschman (HHI): concentración del mercado global
- [x] Capítulo Colombia
- [x] Casos atípicos (Ecuador, Equatorial Guinea, Nepal)
- [x] 7 figuras exportadas a `reports/figures/`

### Bloque 3 · Clustering de arquetipos de mercado (3 h)

**Notebook:** `notebooks/02_clustering.ipynb`

- [x] Feature engineering: CAGR, volatilidad (CV), pendiente normalizada, log-magnitud, ratio de crecimiento
- [x] Normalización con StandardScaler
- [x] K-Means con k=4 (silhouette 0.390 pero 4 segmentos accionables vs k=2 con 0.456 pero solo 2 grupos)
- [x] Nombres de negocio: Hipercrecimiento (2), Emergentes en expansión (8), Mercados maduros estables (31), Mercados en contracción (14)
- [x] Visualización PCA 2D
- [x] Fichas descriptivas por cluster
- [x] Exportado `data/processed/clusters.csv`

---

## Día 2

### Bloque 4 · Forecasting de demanda (3 h)

**Notebook:** `notebooks/03_forecasting.ipynb`

- [x] Filtrado de países con datos suficientes (48 de 55, 7 excluidos por exceso de ceros)
- [x] Validación walk-forward: train 1990-2014, test 2015-2019
- [x] Modelos implementados:
  - Baseline: Naive (último valor) y Drift (tendencia lineal)
  - Principal: Holt-Winters (tendencia aditiva amortiguada, sin estacionalidad)
- [x] MASE como métrica principal (mediana Holt-Winters: 0.649)
- [x] Forecast 2020/21 → 2024/25 con intervalos de confianza al 80% y 95%
- [x] Ranking de crecimiento proyectado (top: Kenya +24.8%, Colombia +21.2%)
- [x] Exportados `data/processed/forecasts.csv` y `growth_projections.csv`

### Bloque 5 · Matriz de oportunidades (1.5 h)

**Notebook:** `notebooks/04_oportunidades.ipynb`

- [x] Opportunity score: crecimiento (40%) + tamaño (35%) + estabilidad (25%)
- [x] Matriz BCG adaptada: 18 Estrellas, 14 Interrogantes, 6 Vacas Lecheras, 10 Perros
- [x] Tabla de recomendación por país
- [x] Exportado `data/processed/bcg_matrix.csv`

### Bloque 6 · Capa LLM con Claude API (3 h)

**Notebook:** `notebooks/05_llm_demo.ipynb` · **Módulo:** `src/llm.py`

- [x] Cliente Anthropic configurado desde `.env`
- [x] Función `generar_ficha_pais(pais)`: recibe datos estructurados, devuelve ficha ejecutiva
- [x] Prompt templates en `src/llm.py`
- [x] Cache de respuestas en disco (11 países pre-generados)
- [x] Chat analítico integrado en Streamlit

### Bloque 7 · Dashboard Streamlit (2 h)

**Archivo:** `app/main.py`

- [x] Tab Panorama: Matriz BCG interactiva (Plotly) + ranking de oportunidades + tabla completa
- [x] Tab Ficha País: dropdown → serie histórica con forecast + ficha ejecutiva por Claude
- [x] Tab Chat Analítico: preguntas en lenguaje natural respondidas con datos del pipeline

### Bloque 8 · Presentación ejecutiva (2 h)

**Archivo:** `reports/presentacion.pptx`

- [x] 17 slides: portada, contexto, supuestos, EDA (3 slides), clustering (2), forecasting (2), BCG (2), LLM, demo, roadmap producción, cierre
- [x] 12 figuras de los notebooks integradas

---

## Stack técnico

- **Lenguaje:** Python 3.11+
- **Gestión de dependencias:** `uv`
- **Análisis:** pandas, numpy
- **Visualización:** matplotlib, seaborn, plotly
- **ML:** scikit-learn (K-Means), statsmodels (Holt-Winters)
- **LLM:** Anthropic SDK (Claude Sonnet 4.5)
- **Dashboard:** Streamlit
- **Notebooks:** Jupyter

---

## Supuestos documentados

1. **Unidad de medida:** los valores no son tazas individuales. Cross-referencia con datos de la ICO para Brasil sugiere una escala de ~100x vs bolsas de 60kg. La unidad exacta no afecta análisis de tendencias ni segmentación.
2. **Ceros = datos faltantes:** no representan ausencia real de consumo. Se clasificaron por severidad y los países con >27% de ceros se excluyeron del forecasting.
3. **Precio → Demanda:** el dataset no contiene precios. Se reformuló como proyección de demanda futura con intervalos de confianza.
4. **`Total_domestic_consumption`:** verificado que coincide exactamente con la suma de columnas anuales para los 55 países.
