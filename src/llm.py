"""
Capa LLM — Generación de fichas ejecutivas con Claude API.
High Garden Coffee — Reto Técnico NTT Data.
"""

import hashlib
import json
from pathlib import Path

import pandas as pd
from anthropic import Anthropic
from dotenv import load_dotenv

# ── Configuración ──────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CACHE_DIR = ROOT / "llm_cache"
CACHE_DIR.mkdir(exist_ok=True)

MODEL = "claude-sonnet-4-5-20250929"
MAX_TOKENS = 1500

# ── Cliente ────────────────────────────────────────────────────────────────────

client = Anthropic()  # usa ANTHROPIC_API_KEY del entorno

# ── Carga de datos procesados ──────────────────────────────────────────────────

PROCESSED = ROOT / "data" / "processed"


def _load_data() -> dict[str, pd.DataFrame]:
    """Carga todos los CSV procesados una sola vez."""
    return {
        "clusters": pd.read_csv(PROCESSED / "clusters.csv"),
        "growth": pd.read_csv(PROCESSED / "growth_projections.csv"),
        "bcg": pd.read_csv(PROCESSED / "bcg_matrix.csv"),
        "forecasts": pd.read_csv(PROCESSED / "forecasts.csv"),
    }


_data: dict[str, pd.DataFrame] | None = None


def get_data() -> dict[str, pd.DataFrame]:
    global _data
    if _data is None:
        _data = _load_data()
    return _data


# ── Funciones auxiliares ───────────────────────────────────────────────────────


def get_country_data(country: str) -> dict | None:
    """
    Recopila todos los datos disponibles de un país en un dict estructurado.
    Retorna None si el país no existe en los datos.
    """
    data = get_data()

    # Buscar en BCG (tiene la info más completa)
    bcg_row = data["bcg"][data["bcg"]["country"] == country]
    if bcg_row.empty:
        # Intentar búsqueda parcial
        matches = data["bcg"][
            data["bcg"]["country"].str.contains(country, case=False, na=False)
        ]
        if matches.empty:
            return None
        bcg_row = matches.iloc[[0]]
        country = bcg_row.iloc[0]["country"]

    bcg_info = bcg_row.iloc[0].to_dict()

    # Cluster info
    cluster_row = data["clusters"][data["clusters"]["country"] == country]
    cluster_info = cluster_row.iloc[0].to_dict() if not cluster_row.empty else {}

    # Forecasts
    fc = data["forecasts"][data["forecasts"]["country"] == country]
    forecast_list = []
    if not fc.empty:
        for _, row in fc.iterrows():
            forecast_list.append({
                "year": row["year"],
                "forecast": round(row["forecast"]),
                "lower_80": round(row["lower_80"]),
                "upper_80": round(row["upper_80"]),
                "lower_95": round(row["lower_95"]),
                "upper_95": round(row["upper_95"]),
            })

    return {
        "country": country,
        "coffee_type": bcg_info.get("coffee_type", "N/A"),
        "bcg_quadrant": bcg_info.get("bcg_quadrant", "N/A"),
        "last_real_consumption": bcg_info.get("last_real", 0),
        "growth_pct": round(bcg_info.get("growth_pct", 0), 2),
        "opportunity_score": bcg_info.get("opportunity_score", 0),
        "recommendation": bcg_info.get("recomendacion", "N/A"),
        "cluster_name": cluster_info.get("cluster_name", bcg_info.get("cluster_name", "N/A")),
        "cagr": round(cluster_info.get("cagr", 0), 4),
        "volatility": round(cluster_info.get("volatility", 0), 3),
        "forecasts": forecast_list,
    }


def list_countries() -> list[str]:
    """Lista todos los países disponibles en la matriz BCG."""
    return sorted(get_data()["bcg"]["country"].tolist())


# ── Prompt template ────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """Eres un analista senior de mercados internacionales de café trabajando para High Garden Coffee, una exportadora internacional.

Tu rol es generar fichas ejecutivas concisas y accionables sobre mercados de café, basándote exclusivamente en los datos proporcionados.

Reglas:
- Escribe en español profesional
- Sé conciso: máximo 400 palabras por ficha
- Usa datos concretos del contexto (números, porcentajes)
- Incluye una recomendación estratégica clara al final
- No inventes datos que no estén en el contexto
- Estructura la ficha con encabezados claros usando markdown"""

FICHA_TEMPLATE = """Genera una ficha ejecutiva para el mercado de café de **{country}** con los siguientes datos:

## Datos del mercado
- **Tipo de café:** {coffee_type}
- **Consumo reciente (último año real):** {last_real_consumption:,.0f}
- **CAGR histórico:** {cagr:.2%}
- **Volatilidad:** {volatility:.3f}

## Clasificación estratégica
- **Cluster:** {cluster_name}
- **Cuadrante BCG:** {bcg_quadrant}
- **Score de oportunidad:** {opportunity_score:.3f}
- **Crecimiento proyectado 2025:** {growth_pct:+.1f}%

## Proyecciones de demanda 2021-2025
{forecast_table}

## Instrucciones
Genera la ficha ejecutiva con estas secciones:
1. **Perfil del mercado** — descripción breve del país como mercado cafetero
2. **Dinámica de crecimiento** — análisis del CAGR, volatilidad y tendencia
3. **Proyección y riesgo** — qué esperar al 2025, con mención de los intervalos de confianza
4. **Recomendación estratégica** — acción concreta para High Garden Coffee basada en el cuadrante BCG y el cluster"""


def _format_forecast_table(forecasts: list[dict]) -> str:
    """Formatea la lista de forecasts como tabla markdown."""
    if not forecasts:
        return "No hay proyecciones disponibles para este país."

    lines = ["| Año | Pronóstico | Rango 80% | Rango 95% |"]
    lines.append("|-----|-----------|-----------|-----------|")
    for f in forecasts:
        lines.append(
            f"| {f['year']} | {f['forecast']:,.0f} | "
            f"[{f['lower_80']:,.0f} — {f['upper_80']:,.0f}] | "
            f"[{f['lower_95']:,.0f} — {f['upper_95']:,.0f}] |"
        )
    return "\n".join(lines)


# ── Cache ──────────────────────────────────────────────────────────────────────


def _cache_key(country: str) -> str:
    """Genera una clave de cache determinística."""
    return hashlib.md5(f"ficha_v1_{country}".encode()).hexdigest()


def _get_cached(country: str) -> str | None:
    """Recupera respuesta cacheada si existe."""
    path = CACHE_DIR / f"{_cache_key(country)}.json"
    if path.exists():
        data = json.loads(path.read_text())
        return data.get("response")
    return None


def _save_cache(country: str, response: str) -> None:
    """Guarda respuesta en cache."""
    path = CACHE_DIR / f"{_cache_key(country)}.json"
    path.write_text(json.dumps({
        "country": country,
        "response": response,
    }, ensure_ascii=False, indent=2))


# ── Función principal ──────────────────────────────────────────────────────────


def generar_ficha_pais(country: str, use_cache: bool = True) -> str:
    """
    Genera una ficha ejecutiva de un país usando Claude API.

    Args:
        country: Nombre del país (puede ser parcial, case-insensitive)
        use_cache: Si True, usa respuesta cacheada si existe

    Returns:
        Ficha ejecutiva en formato markdown
    """
    # Recopilar datos
    info = get_country_data(country)
    if info is None:
        return f"Error: país '{country}' no encontrado en los datos procesados."

    real_country = info["country"]

    # Revisar cache
    if use_cache:
        cached = _get_cached(real_country)
        if cached:
            return cached

    # Construir prompt
    forecast_table = _format_forecast_table(info["forecasts"])

    user_prompt = FICHA_TEMPLATE.format(
        country=real_country,
        coffee_type=info["coffee_type"],
        last_real_consumption=info["last_real_consumption"],
        cagr=info["cagr"],
        volatility=info["volatility"],
        cluster_name=info["cluster_name"],
        bcg_quadrant=info["bcg_quadrant"],
        opportunity_score=info["opportunity_score"],
        growth_pct=info["growth_pct"],
        forecast_table=forecast_table,
    )

    # Llamar a Claude
    message = client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    response = message.content[0].text

    # Cachear
    _save_cache(real_country, response)

    return response


def generar_fichas_batch(countries: list[str] | None = None) -> dict[str, str]:
    """
    Genera fichas para múltiples países.
    Si countries es None, genera para los top 10 por opportunity_score.
    """
    if countries is None:
        bcg = get_data()["bcg"].sort_values("opportunity_score", ascending=False)
        countries = bcg["country"].head(10).tolist()

    results = {}
    for c in countries:
        results[c] = generar_ficha_pais(c)

    return results
