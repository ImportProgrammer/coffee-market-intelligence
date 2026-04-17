"""
Carga y transformación del dataset de consumo doméstico de café.
High Garden Coffee — Reto Técnico NTT Data.
"""

from pathlib import Path

import pandas as pd
import numpy as np

# ── Rutas ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "coffee_db.parquet"
PROCESSED_DIR = ROOT / "data" / "processed"

# ── Columnas auxiliares (no son años-cosecha) ────────────────────────────────

META_COLS = ["Country", "Coffee type", "Total_domestic_consumption"]

# ── Funciones de carga ───────────────────────────────────────────────────────


def load_raw() -> pd.DataFrame:
    """Carga el parquet original sin transformaciones."""
    return pd.read_parquet(RAW_PATH)


def year_columns(df: pd.DataFrame) -> list[str]:
    """Devuelve las columnas que representan años-cosecha (ej. '1990/91')."""
    return [c for c in df.columns if c not in META_COLS]


def to_long(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma el dataset de formato wide a long.

    Resultado:
        country, coffee_type, year, year_start, consumption
    """
    ycols = year_columns(df)

    long = df.melt(
        id_vars=["Country", "Coffee type"],
        value_vars=ycols,
        var_name="year",
        value_name="consumption",
    )

    long = long.rename(columns={"Country": "country", "Coffee type": "coffee_type"})

    # Extraer el primer año de la cosecha como entero (ej. '1990/91' → 1990)
    long["year_start"] = long["year"].str[:4].astype(int)

    long = long.sort_values(["country", "year_start"]).reset_index(drop=True)

    return long


def load_long() -> pd.DataFrame:
    """Atajo: carga el parquet y lo transforma a formato long."""
    return to_long(load_raw())


def validate_total(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compara Total_domestic_consumption con la suma real de columnas anuales.

    Retorna un DataFrame con:
        country, total_reported, total_calculated, difference, pct_diff
    """
    ycols = year_columns(df)

    result = pd.DataFrame({
        "country": df["Country"],
        "total_reported": df["Total_domestic_consumption"],
        "total_calculated": df[ycols].sum(axis=1),
    })

    result["difference"] = result["total_reported"] - result["total_calculated"]
    result["pct_diff"] = (
        result["difference"] / result["total_calculated"].replace(0, np.nan) * 100
    ).round(2)

    return result.sort_values("pct_diff", key=abs, ascending=False).reset_index(drop=True)


def zero_severity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clasifica cada país por la cantidad de ceros en sus series anuales.

    Categorías:
        - 'clean': 0 ceros
        - 'low': 1-4 ceros
        - 'medium': 5-20 ceros
        - 'high': >20 ceros
    """
    ycols = year_columns(df)

    result = pd.DataFrame({
        "country": df["Country"],
        "coffee_type": df["Coffee type"],
        "zero_count": (df[ycols] == 0).sum(axis=1),
    })

    conditions = [
        result["zero_count"] == 0,
        result["zero_count"] < 5,
        result["zero_count"] <= 20,
    ]
    choices = ["clean", "low", "medium"]
    result["severity"] = np.select(conditions, choices, default="high")

    return result.sort_values("zero_count", ascending=False).reset_index(drop=True)


def cagr(series: pd.Series, periods: int | None = None) -> float:
    """
    Calcula la tasa de crecimiento anual compuesto (CAGR).

    Si el valor inicial es 0, usa el primer valor no-cero.
    Retorna np.nan si no es calculable.
    """
    s = series.values
    nonzero = s[s > 0]

    if len(nonzero) < 2:
        return np.nan

    start = nonzero[0]
    end = nonzero[-1]

    if periods is None:
        periods = len(nonzero) - 1

    if periods == 0 or start == 0:
        return np.nan

    return (end / start) ** (1 / periods) - 1
