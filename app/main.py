"""
High Garden Coffee — Dashboard de Inteligencia de Mercados
Reto Técnico NTT Data · Juan Manuel Gómez Cárdenas

Ejecutar: streamlit run app/main.py
"""

import sys
from pathlib import Path

# Agregar raíz del proyecto al path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import load_long
from src.llm import generar_ficha_pais, get_country_data, list_countries, get_data

# ── Configuración de página ────────────────────────────────────────────────────

st.set_page_config(
    page_title="High Garden Coffee — Inteligencia de Mercados",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS personalizado ──────────────────────────────────────────────────────────

st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .stMetric { border: 1px solid #e0e0e0; border-radius: 8px; padding: 12px; }
    h1 { color: #2E86AB; }
</style>
""", unsafe_allow_html=True)


# ── Carga de datos (cacheada por Streamlit) ────────────────────────────────────


@st.cache_data
def load_all_data():
    """Carga todos los datasets necesarios."""
    data = get_data()
    historical = load_long()
    return {
        "bcg": data["bcg"],
        "clusters": data["clusters"],
        "growth": data["growth"],
        "forecasts": data["forecasts"],
        "historical": historical,
    }


data = load_all_data()

# ── Header ─────────────────────────────────────────────────────────────────────

st.title("☕ High Garden Coffee — Inteligencia de Mercados")
st.caption("Dashboard analítico de consumo doméstico de café · 55 países · 1990-2025")

# ── Tabs principales ──────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["📊 Panorama", "🔍 Ficha País", "💬 Chat Analítico"])

# ==============================================================================
# TAB 1: PANORAMA
# ==============================================================================

with tab1:
    st.header("Panorama Global del Mercado")

    # ── Métricas resumen ───────────────────────────────────────────────────
    bcg = data["bcg"]
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Países analizados", len(bcg))
    with col2:
        st.metric("Estrellas", len(bcg[bcg["bcg_quadrant"] == "Estrella"]))
    with col3:
        median_growth = bcg["growth_pct"].median()
        st.metric("Crecimiento mediano", f"{median_growth:+.1f}%")
    with col4:
        top_country = bcg.sort_values("opportunity_score", ascending=False).iloc[0]
        st.metric("Top oportunidad", top_country["country"])

    st.divider()

    # ── Matriz BCG interactiva ─────────────────────────────────────────────
    st.subheader("Matriz BCG Adaptada")

    bcg_colors = {
        "Estrella": "#06D6A0",
        "Vaca Lechera": "#2E86AB",
        "Interrogante": "#F4A261",
        "Perro": "#E84855",
    }

    # Preparar columna de tamaño legible para el tooltip
    bcg_plot = bcg.copy()
    bcg_plot["log_size"] = np.log10(bcg_plot["last_real"].clip(lower=1))
    bcg_plot["consumo_fmt"] = bcg_plot["last_real"].apply(
        lambda x: f"{x/1e6:,.1f}M" if x >= 1e6 else f"{x:,.0f}"
    )
    bcg_plot["growth_fmt"] = bcg_plot["growth_pct"].apply(lambda x: f"{x:+.1f}%")
    bcg_plot["score_fmt"] = bcg_plot["opportunity_score"].apply(lambda x: f"{x:.2f}")

    fig_bcg = px.scatter(
        bcg_plot,
        x="log_size",
        y="growth_pct",
        color="bcg_quadrant",
        color_discrete_map=bcg_colors,
        hover_name="country",
        hover_data={
            "log_size": False,
            "coffee_type": True,
            "consumo_fmt": True,
            "growth_fmt": True,
            "score_fmt": True,
            "cluster_name": True,
            "growth_pct": False,
            "bcg_quadrant": False,
        },
        size=bcg_plot["opportunity_score"] * 30 + 5,
        labels={
            "log_size": "Tamaño del mercado (log10)",
            "growth_pct": "Crecimiento proyectado (%)",
            "bcg_quadrant": "Cuadrante",
            "coffee_type": "Tipo café",
            "consumo_fmt": "Consumo actual",
            "growth_fmt": "Crecimiento",
            "score_fmt": "Score",
            "cluster_name": "Cluster",
        },
    )

    size_threshold = bcg["last_real"].median()
    growth_threshold = 0

    fig_bcg.add_hline(y=growth_threshold, line_dash="dash", line_color="gray", opacity=0.4)
    fig_bcg.add_vline(x=np.log10(size_threshold), line_dash="dash", line_color="gray", opacity=0.4)

    # Anotaciones de cuadrante
    x_mid_right = (np.log10(size_threshold) + bcg_plot["log_size"].max()) / 2
    x_mid_left = (bcg_plot["log_size"].min() + np.log10(size_threshold)) / 2
    y_mid_up = bcg_plot["growth_pct"].max() * 0.75
    y_mid_down = bcg_plot["growth_pct"].min() * 0.5

    for text, x, y in [
        ("ESTRELLAS", x_mid_right, y_mid_up),
        ("INTERROGANTES", x_mid_left, y_mid_up),
        ("VACAS LECHERAS", x_mid_right, y_mid_down),
        ("PERROS", x_mid_left, y_mid_down),
    ]:
        fig_bcg.add_annotation(
            x=x, y=y, text=text,
            showarrow=False, font=dict(size=14, color="rgba(0,0,0,0.08)"),
        )

    fig_bcg.update_layout(
        height=550,
        title="Clasificación estratégica de mercados",
        legend_title="Cuadrante BCG",
        xaxis_title="Tamaño del mercado (log10 consumo reciente)",
        yaxis_title="Crecimiento proyectado 2020→2025 (%)",
    )

    st.plotly_chart(fig_bcg, width="stretch")

    # ── Ranking de oportunidades ───────────────────────────────────────────
    st.subheader("Top 15 Mercados por Opportunity Score")

    top15 = bcg.sort_values("opportunity_score", ascending=False).head(15)

    fig_rank = px.bar(
        top15,
        x="opportunity_score",
        y="country",
        orientation="h",
        color="bcg_quadrant",
        color_discrete_map=bcg_colors,
        hover_data={"growth_pct": ":+.1f", "cluster_name": True},
        labels={
            "opportunity_score": "Score de Oportunidad",
            "country": "",
            "bcg_quadrant": "Cuadrante",
        },
    )
    fig_rank.update_layout(
        height=450,
        yaxis={"categoryorder": "total ascending"},
        showlegend=True,
    )
    st.plotly_chart(fig_rank, width="stretch")

    # ── Tabla completa ─────────────────────────────────────────────────────
    with st.expander("Ver tabla completa de clasificación"):
        display_bcg = bcg[["country", "coffee_type", "bcg_quadrant", "growth_pct",
                           "opportunity_score", "cluster_name", "recomendacion"]].copy()
        display_bcg = display_bcg.sort_values("opportunity_score", ascending=False)
        display_bcg.columns = ["País", "Tipo café", "Cuadrante", "Crecimiento %",
                               "Score", "Cluster", "Recomendación"]
        st.dataframe(display_bcg, width="stretch", hide_index=True)


# ==============================================================================
# TAB 2: FICHA PAÍS
# ==============================================================================

with tab2:
    st.header("Ficha Ejecutiva por País")

    countries = list_countries()
    default_idx = countries.index("Colombia") if "Colombia" in countries else 0

    selected_country = st.selectbox(
        "Selecciona un país",
        countries,
        index=default_idx,
        key="country_selector",
    )

    if selected_country:
        country_info = get_country_data(selected_country)

        if country_info is None:
            st.error(f"No se encontraron datos para {selected_country}")
        else:
            # ── Métricas del país ──────────────────────────────────────────
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Cuadrante BCG", country_info["bcg_quadrant"])
            with col2:
                st.metric("Crecimiento proyectado", f"{country_info['growth_pct']:+.1f}%")
            with col3:
                st.metric("Opportunity Score", f"{country_info['opportunity_score']:.3f}")
            with col4:
                st.metric("Cluster", country_info["cluster_name"])

            st.divider()

            # ── Layout: gráfico + ficha ────────────────────────────────────
            chart_col, ficha_col = st.columns([1, 1])

            with chart_col:
                st.subheader("Serie histórica + Pronóstico")

                # Datos históricos
                hist = data["historical"]
                country_hist = hist[hist["country"] == selected_country].copy()

                fig_ts = go.Figure()

                # Línea histórica
                fig_ts.add_trace(go.Scatter(
                    x=country_hist["year_start"],
                    y=country_hist["consumption"],
                    mode="lines+markers",
                    name="Histórico",
                    line=dict(color="#2E86AB", width=2),
                    marker=dict(size=4),
                ))

                # Forecasts si existen
                fc = data["forecasts"]
                country_fc = fc[fc["country"] == selected_country].copy()

                if not country_fc.empty:
                    # Conectar último punto histórico con primer forecast
                    last_hist_year = country_hist["year_start"].max()
                    last_hist_val = country_hist[
                        country_hist["year_start"] == last_hist_year
                    ]["consumption"].values[0]

                    fc_years = [last_hist_year] + country_fc["year_start"].tolist()
                    fc_vals = [last_hist_val] + country_fc["forecast"].tolist()
                    fc_lower80 = [last_hist_val] + country_fc["lower_80"].tolist()
                    fc_upper80 = [last_hist_val] + country_fc["upper_80"].tolist()
                    fc_lower95 = [last_hist_val] + country_fc["lower_95"].tolist()
                    fc_upper95 = [last_hist_val] + country_fc["upper_95"].tolist()

                    # Banda 95%
                    fig_ts.add_trace(go.Scatter(
                        x=fc_years + fc_years[::-1],
                        y=fc_upper95 + fc_lower95[::-1],
                        fill="toself",
                        fillcolor="rgba(244,162,97,0.15)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="IC 95%",
                        showlegend=True,
                    ))

                    # Banda 80%
                    fig_ts.add_trace(go.Scatter(
                        x=fc_years + fc_years[::-1],
                        y=fc_upper80 + fc_lower80[::-1],
                        fill="toself",
                        fillcolor="rgba(244,162,97,0.3)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="IC 80%",
                        showlegend=True,
                    ))

                    # Línea forecast
                    fig_ts.add_trace(go.Scatter(
                        x=fc_years,
                        y=fc_vals,
                        mode="lines+markers",
                        name="Pronóstico",
                        line=dict(color="#F4A261", width=2, dash="dash"),
                        marker=dict(size=5),
                    ))

                fig_ts.update_layout(
                    height=400,
                    xaxis_title="Año",
                    yaxis_title="Consumo doméstico",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                    margin=dict(t=40),
                )

                st.plotly_chart(fig_ts, width="stretch")

                # Tabla de proyecciones
                if not country_fc.empty:
                    with st.expander("Tabla de proyecciones"):
                        fc_display = country_fc[["year", "forecast", "lower_80",
                                                  "upper_80", "lower_95", "upper_95"]].copy()
                        fc_display.columns = ["Año", "Pronóstico", "Inf 80%",
                                              "Sup 80%", "Inf 95%", "Sup 95%"]
                        for c in fc_display.columns[1:]:
                            fc_display[c] = fc_display[c].apply(lambda x: f"{x:,.0f}")
                        st.dataframe(fc_display, width="stretch", hide_index=True)

            with ficha_col:
                st.subheader("Análisis ejecutivo (Claude AI)")

                with st.spinner("Generando ficha ejecutiva..."):
                    ficha = generar_ficha_pais(selected_country)

                st.markdown(ficha)


# ── Funciones del chat (definidas antes de usarse) ─────────────────────────────


def _build_data_context() -> str:
    """Construye un resumen de datos para el contexto del chat."""
    bcg = data["bcg"]

    estrellas = bcg[bcg["bcg_quadrant"] == "Estrella"].sort_values(
        "opportunity_score", ascending=False
    )
    interrogantes = bcg[bcg["bcg_quadrant"] == "Interrogante"].sort_values(
        "opportunity_score", ascending=False
    )
    vacas = bcg[bcg["bcg_quadrant"] == "Vaca Lechera"].sort_values(
        "opportunity_score", ascending=False
    )
    perros = bcg[bcg["bcg_quadrant"] == "Perro"].sort_values(
        "opportunity_score", ascending=False
    )

    lines = ["## Datos de mercado disponibles\n"]

    lines.append(f"**Total países analizados:** {len(bcg)}")
    lines.append(f"**Crecimiento mediano proyectado:** {bcg['growth_pct'].median():+.1f}%\n")

    lines.append(f"### Estrellas ({len(estrellas)} países) — INVERTIR")
    for _, r in estrellas.iterrows():
        lines.append(
            f"- {r['country']} ({r['coffee_type']}): "
            f"crecimiento {r['growth_pct']:+.1f}%, score {r['opportunity_score']:.3f}"
        )

    lines.append(f"\n### Interrogantes ({len(interrogantes)} países) — EVALUAR")
    for _, r in interrogantes.iterrows():
        lines.append(
            f"- {r['country']} ({r['coffee_type']}): "
            f"crecimiento {r['growth_pct']:+.1f}%, score {r['opportunity_score']:.3f}"
        )

    lines.append(f"\n### Vacas Lecheras ({len(vacas)} países) — OPTIMIZAR")
    for _, r in vacas.iterrows():
        lines.append(
            f"- {r['country']} ({r['coffee_type']}): "
            f"crecimiento {r['growth_pct']:+.1f}%, score {r['opportunity_score']:.3f}"
        )

    lines.append(f"\n### Perros ({len(perros)} países) — DEPRIORITIZAR")
    for _, r in perros.iterrows():
        lines.append(
            f"- {r['country']} ({r['coffee_type']}): "
            f"crecimiento {r['growth_pct']:+.1f}%, score {r['opportunity_score']:.3f}"
        )

    return "\n".join(lines)


@st.cache_data
def _get_data_context():
    return _build_data_context()


def _chat_response(user_question: str) -> str:
    """Genera una respuesta analítica usando Claude API."""
    from anthropic import Anthropic
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    client = Anthropic()

    data_context = _get_data_context()

    system = """Eres un analista senior de mercados internacionales de café para High Garden Coffee, una exportadora internacional.

Responde preguntas sobre mercados de café basándote EXCLUSIVAMENTE en los datos proporcionados.

Reglas:
- Responde en español profesional y conciso
- Usa datos concretos (números, porcentajes) del contexto
- Si la pregunta no se puede responder con los datos disponibles, dilo claramente
- Máximo 300 palabras por respuesta
- Incluye recomendaciones accionables cuando sea pertinente"""

    user_message = f"""## Datos de referencia
{data_context}

## Pregunta del usuario
{user_question}"""

    message = client.messages.create(
        model="claude-sonnet-4-5-20250929",
        max_tokens=1000,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )

    return message.content[0].text


# ==============================================================================
# TAB 3: CHAT ANALÍTICO
# ==============================================================================

with tab3:
    st.header("Chat Analítico")
    st.caption("Haz preguntas sobre los mercados de café en lenguaje natural")

    # Sistema de chat con historial
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Mostrar historial
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input del usuario
    if prompt := st.chat_input("Ej: ¿Cuáles son los mejores mercados para invertir en café arábica?"):
        # Agregar mensaje del usuario
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generar respuesta
        with st.chat_message("assistant"):
            with st.spinner("Analizando..."):
                response = _chat_response(prompt)
            st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})
