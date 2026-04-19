# High Garden Coffee — Solución Analítica de Mercados Cafeteros

> Reto técnico · NTT Data · Ingeniería de Machine Learning

Solución de analítica avanzada sobre datos históricos de consumo doméstico de café (55 países, 1990-2020), diseñada para identificar oportunidades de expansión internacional para una empresa exportadora.

---

## Contexto

**High Garden Coffee** busca aprovechar sus datos históricos para identificar tendencias de consumo, proyectar demanda futura y priorizar mercados.

El dataset contiene consumo doméstico de café para 55 países productores y 4 clasificaciones de tipo de café (Arabica, Robusta, Arabica/Robusta, Robusta/Arabica), cubriendo 30 años-cosecha (1990/91 a 2019/20).

### Reformulación del problema

El enunciado solicita identificar "rangos de precios futuros", pero el dataset contiene volumen de consumo, no precios. Dado que los precios del café se determinan en bolsas internacionales (fuera del control de una exportadora), se reformula el objetivo como **rangos de demanda futura con intervalos de confianza**, proyectando consumo doméstico por país para los próximos 5 años.

---

## Arquitectura

```
┌──────────────────────────────────────────────────┐
│              CAPA DE PRESENTACIÓN                 │
│         Streamlit App · Presentación .pptx        │
└──────────────────────────────────────────────────┘
                        ▲
┌──────────────────────────────────────────────────┐
│            CAPA DE IA GENERATIVA                  │
│    Fichas ejecutivas · Chat analítico             │
│           Claude Sonnet 4.5 (Anthropic)           │
└──────────────────────────────────────────────────┘
                        ▲
┌──────────────────────────────────────────────────┐
│              CAPA ANALÍTICA (ML)                  │
│  EDA · K-Means Clustering · Holt-Winters Forecast │
│           Matriz BCG · Opportunity Score          │
└──────────────────────────────────────────────────┘
                        ▲
┌──────────────────────────────────────────────────┐
│                CAPA DE DATOS                      │
│       Dataset Parquet · Transformaciones          │
└──────────────────────────────────────────────────┘
```

---

## Componentes

### 1. Análisis Exploratorio (EDA)

Análisis del dataset con enfoque de storytelling: evolución global, rankings, CAGR por país, concentración de mercado (HHI), análisis por tipo de café, capítulo Colombia, y casos atípicos.

### 2. Clustering de Arquetipos

Segmentación no supervisada (K-Means) sobre features derivadas (CAGR, volatilidad, pendiente, magnitud, ratio de crecimiento). Se identificaron 4 arquetipos: Hipercrecimiento, Emergentes en expansión, Mercados maduros estables, y Mercados en contracción.

### 3. Forecasting de Demanda

Proyección 2020-2025 con Holt-Winters (Exponential Smoothing) para 48 países. Validación walk-forward con MASE como métrica principal. Incluye intervalos de confianza al 80% y 95%.

### 4. Matriz de Oportunidades

Matriz BCG adaptada que cruza tamaño actual vs. crecimiento proyectado. Se genera un opportunity score ponderado (crecimiento 40%, tamaño 35%, estabilidad 25%) para rankear mercados.

### 5. Capa de IA Generativa

Fichas ejecutivas por país generadas con Claude Sonnet 4.5, combinando datos de forecast, cluster y BCG. Chat analítico en lenguaje natural integrado en el dashboard.

---

## Estructura del repositorio

```
coffee-market-intelligence/
├── data/
│   ├── raw/                     # Dataset original (.parquet)
│   └── processed/               # Clusters, forecasts, BCG matrix
├── notebooks/
│   ├── 01_eda.ipynb             # Análisis exploratorio
│   ├── 02_clustering.ipynb      # Segmentación de mercados
│   ├── 03_forecasting.ipynb     # Proyecciones de demanda
│   ├── 04_oportunidades.ipynb   # Matriz BCG y scoring
│   └── 05_llm_demo.ipynb       # Demo de fichas con Claude API
├── src/
│   ├── data.py                  # Carga y transformación del dataset
│   └── llm.py                   # Cliente Anthropic, prompts, cache
├── app/
│   └── main.py                  # Dashboard Streamlit (3 pestañas)
├── reports/
│   └── figures/                 # 12 gráficos exportados
├── pyproject.toml
├── .env.example
├── README.md
└── Roadmap.md
```

---

## Instalación y ejecución

### Prerrequisitos

- Python 3.11+
- [`uv`](https://docs.astral.sh/uv/)
- API key de Anthropic (para la capa generativa)

### Setup

```bash
git clone <url-del-repo>
cd coffee-market-intelligence

# Instalar dependencias
uv sync

# Configurar API key
cp .env.example .env
# Editar .env con tu ANTHROPIC_API_KEY
```

### Ejecutar

```bash
# Notebooks
uv run jupyter lab

# Dashboard
uv run streamlit run app/main.py
```

---

## Decisiones técnicas

| Tema               | Decisión                 | Justificación                                                                         |
| ------------------ | ------------------------ | ------------------------------------------------------------------------------------- |
| Precio → Demanda   | Proyectar demanda futura | Dataset no contiene precios; demanda es más accionable para una exportadora           |
| Unidad de medida   | Se documenta sin asumir  | Cross-referencia con ICO sugiere escala ~100x vs bolsas de 60kg; no afecta tendencias |
| Ceros en datos     | Exclusión por severidad  | 7 países con >27% ceros excluidos del forecast; se documentan                         |
| Modelo de forecast | Holt-Winters (damped)    | Robusto para series de 30 puntos; captura tendencia sin sobreajustar                  |
| Clustering         | K-Means, k=4             | k=2 tenía mejor silhouette pero solo 2 grupos; k=4 da 4 perfiles accionables          |
| Métrica de error   | MASE                     | Robusta a escalas distintas y valores bajos, a diferencia de MAPE                     |

---

## Resultados principales

- **48 mercados** analizados con forecast confiable
- **18 Estrellas** identificadas (mercados grandes en crecimiento)
- **Top 3 oportunidades:** Brazil (0.901), Colombia (0.645), Kenya (0.632)
- **MASE mediano** Holt-Winters: 0.649 (35% mejor que naive)
- **Crecimiento global** acumulado: ~156% en 30 años

---

## Autor

**Juan Manuel Gómez Cárdenas**
Senior AI Engineer
