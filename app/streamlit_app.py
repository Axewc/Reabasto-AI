"""Reabasto AI: human approval UI. Run with `make app` (needs the API: `make api`).

Talks only to the FastAPI service through `api_client.ReabastoClient`, with its own
X-API-Key (REABASTO_API_KEY), so every decision is validated and audited by the API.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import altair as alt
import pandas as pd
import presenters as pr
import streamlit as st
from api_client import JSON, ApiAuthError, ApiError, ApiUnavailableError, ReabastoClient

FALLBACK_DATE = date(2017, 5, 24)
STATUS_OPTIONS = ["pending", "approved", "adjusted", "rejected"]


# --- infrastructure -------------------------------------------------------------------


def get_client() -> ReabastoClient:
    """Built per run from the environment; tests monkeypatch `ReabastoClient.from_env`."""
    return ReabastoClient.from_env()


def flash(kind: str, message: str) -> None:
    """Queue a message that survives the next st.rerun()."""
    st.session_state.setdefault("_flash", []).append((kind, message))


def show_flashes() -> None:
    for kind, message in st.session_state.pop("_flash", []):
        getattr(st, kind)(message)


def show_api_error(exc: ApiError) -> None:
    if isinstance(exc, ApiAuthError):
        st.error(exc.message)
    elif exc.status_code == 503:
        st.warning(exc.message)
    else:
        prefix = f"Error {exc.status_code}: " if exc.status_code else ""
        st.error(prefix + exc.message)


def guarded(render: Callable[..., None], *args) -> None:
    """Run one view; an API error becomes a message instead of a traceback."""
    try:
        render(*args)
    except ApiError as exc:
        show_api_error(exc)


def default_day(loads: list[JSON]) -> date:
    latest = pr.latest_load_date(loads)
    return date.fromisoformat(latest) if latest else FALLBACK_DATE


# --- Propuestas -----------------------------------------------------------------------


def render_plan_actions(client: ReabastoClient, day: date) -> None:
    with st.expander(f"Acciones del día {day:%Y-%m-%d}", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Correr plan**")
            limit = st.number_input(
                "Explicar en la corrida (las más riesgosas)",
                min_value=0,
                value=5,
                step=1,
                key="plan_explain_limit",
                help="0 = no explicar ahora; cada explicación tarda ~10 s con el modelo local.",
            )
            if st.button("Correr plan", key="run_plan", type="primary"):
                with st.spinner("Pronosticando y armando propuestas..."):
                    r = client.run_plan(day, explain_limit=int(limit))
                flash(
                    "success",
                    f"Plan {r['fecha']} con modelo {r['modelo_version']}: "
                    f"{r['proposals_written']} propuestas, {r['with_order']} con pedido, "
                    f"{r['explained']} explicadas, {r['explanations_pending']} pendientes de "
                    f"explicar, {r['kept_decided']} decisiones conservadas.",
                )
                st.rerun()
        with c2:
            st.markdown("**Explicar siguientes N**")
            n = st.number_input("N", min_value=1, value=5, step=1, key="explain_n")
            if st.button("Explicar", key="explain_batch"):
                with st.spinner(f"Explicando {int(n)} propuestas con el LLM..."):
                    r = client.explain_batch(day, int(n))
                flash(
                    "success",
                    f"Explicadas {r['explained']}; ya lo estaban {r['already_explained']}; "
                    f"faltan {r['remaining']}.",
                )
                st.rerun()
        with c3:
            st.markdown("**Pedido para SAP**")
            st.caption("Aprobadas y ajustadas del día; la API también lo deja en outbox/.")
            if st.button("Generar export", key="export_orders"):
                st.session_state["order_export"] = client.export_orders(day)
            export = st.session_state.get("order_export")
            if export is not None:
                st.download_button(
                    f"Descargar {export.filename} ({export.lines} líneas)",
                    data=export.content,
                    file_name=export.filename,
                    mime="text/csv",
                    key="download_orders",
                )


def render_filters(items: list[JSON]) -> list[JSON]:
    c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
    riesgos = c1.multiselect("Nivel de riesgo", list(pr.RISK_ORDER), key="f_riesgo")
    familias = c2.multiselect(
        "Familia", sorted({p["proposal"]["familia"] for p in items}), key="f_familia"
    )
    tiendas = c3.multiselect("Tienda", sorted({p["tienda"] for p in items}), key="f_tienda")
    solo = c4.checkbox("Solo con pedido (cantidad > 0)", value=True, key="f_solo")
    return pr.filter_proposals(
        items, riesgos=riesgos, familias=familias, tiendas=tiendas, solo_con_pedido=solo
    )


def render_numbers(p: JSON) -> None:
    prop = p["proposal"]
    uom = prop["uom"]
    cols = st.columns(4)
    cols[0].metric("Existencia", f"{prop['existencia']:g} {uom}")
    cols[1].metric("En tránsito", f"{prop['en_transito']:g} {uom}")
    cols[2].metric("Posición", f"{prop['posicion']:g} {uom}")
    cols[3].metric("Cantidad propuesta", f"{p['cantidad']:g} {uom}")
    cols = st.columns(4)
    cols[0].metric(f"P50 ({prop['horizonte_dias']} días)", f"{prop['p50']:.1f}")
    cols[1].metric(f"P90 ({prop['horizonte_dias']} días)", f"{prop['p90']:.1f}")
    cols[2].metric("Nivel objetivo", f"{prop['nivel_objetivo']:.1f}")
    cols[3].metric("Días de cobertura", f"{prop['dias_cobertura']:.1f}")
    st.caption(
        f"Lead time {prop['lead_time_dias']} días · stock de seguridad "
        f"{prop['diferencia_vs_p50']:.1f} sobre el P50 · modelo {p['modelo_version']}"
    )
    if prop["factores"]:
        st.markdown("**Factores del pronóstico**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "factor": f["nombre"],
                        "dirección": f["direccion"],
                        "unidades": f["unidades"],
                        "feature": f["feature"],
                    }
                    for f in prop["factores"]
                ]
            ),
            hide_index=True,
        )


def render_explanation(client: ReabastoClient, p: JSON) -> None:
    st.markdown("#### Explicación")
    exp = p["explanation"]
    if exp is None:
        if p["cantidad"] <= 0:
            st.caption("Solo se explican propuestas con pedido mayor que cero.")
            return
        st.info("Esta propuesta todavía no tiene explicación.")
        if st.button("Explicar con el LLM", key=f"explain_{p['id']}"):
            with st.spinner("Generando explicación (~10 s con el modelo local)..."):
                client.explain_proposal(p["id"])
            flash("success", f"Propuesta #{p['id']} explicada.")
            st.rerun()
        return
    e = exp["explicacion"]
    st.write(e["resumen"])
    for factor in e["factores"]:
        st.markdown(f"- {factor}")
    c1, c2, c3 = st.columns(3)
    risk = e["nivel_riesgo"]
    c1.markdown(f"Nivel de riesgo: :{pr.RISK_COLOR[risk]}[**{risk}**]")
    c2.markdown(f"Requiere revisión: **{'sí' if e['requiere_revision'] else 'no'}**")
    c3.markdown(f"Estado LLM: **{pr.EXPLANATION_STATUS_LABEL.get(exp['status'], exp['status'])}**")
    if exp["status"] == "fallback":
        st.caption("El modelo no pasó el guardrail numérico; se usó la explicación de plantilla.")


def render_decision(client: ReabastoClient, p: JSON) -> None:
    st.markdown("#### Decisión")
    d = p["decision"]
    if d is not None:
        st.success(
            f"{pr.STATUS_LABEL.get(p['status'], p['status']).capitalize()} por {d['user']} "
            f"el {d['decided_at'][:19].replace('T', ' ')} · cantidad final "
            f"{d['cantidad_final']:g}" + (f" · «{d['comentario']}»" if d["comentario"] else "")
        )
        return
    with st.form(key=f"decision_{p['id']}"):
        cantidad = st.number_input(
            "Cantidad (solo para Ajustar)",
            min_value=0.0,
            value=float(p["cantidad"]),
            step=1.0,
        )
        comentario = st.text_area("Comentario (obligatorio para ajustar o rechazar)")
        c1, c2, c3 = st.columns(3)
        actions = {
            "approve": c1.form_submit_button("Aprobar", type="primary"),
            "adjust": c2.form_submit_button("Ajustar"),
            "reject": c3.form_submit_button("Rechazar"),
        }
    action = next((a for a, pressed in actions.items() if pressed), None)
    if action is None:
        return
    if action in ("adjust", "reject") and not comentario.strip():
        st.error("Ajustar o rechazar exige un comentario.")
        return
    view = client.decide(
        p["id"],
        action,
        cantidad=cantidad if action == "adjust" else None,
        comentario=comentario.strip() or None,
    )
    final = view["decision"]["cantidad_final"] if view.get("decision") else view["cantidad"]
    flash(
        "success",
        f"Propuesta #{p['id']} {pr.STATUS_LABEL.get(view['status'], view['status'])} "
        f"(cantidad final {final:g}).",
    )
    st.rerun()


def render_proposals(client: ReabastoClient, day: date) -> None:
    render_plan_actions(client, day)
    estado = st.selectbox(
        "Estado",
        ["todos", *STATUS_OPTIONS],
        format_func=lambda s: "todos" if s == "todos" else pr.STATUS_LABEL[s],
        key="f_estado",
    )
    items = client.list_proposals(day, None if estado == "todos" else estado)
    if not items:
        st.info(
            f"No hay propuestas para {day:%Y-%m-%d}"
            + ("" if estado == "todos" else f" con estado {pr.STATUS_LABEL[estado]}")
            + ". Corre el plan desde «Acciones del día»."
        )
        return
    shown = pr.sort_riskiest_first(render_filters(items))
    st.caption(f"{len(shown)} de {len(items)} propuestas · ordenadas de mayor a menor riesgo")
    if not shown:
        st.info("Ninguna propuesta cumple los filtros.")
        return
    st.dataframe(
        pd.DataFrame(pr.proposal_rows(shown)),
        hide_index=True,
        height=min(420, 38 + 35 * len(shown)),
        column_config={
            "explicada": st.column_config.CheckboxColumn("explicada"),
            "dias_cobertura": st.column_config.NumberColumn("días cobertura", format="%.1f"),
            "p50": st.column_config.NumberColumn(format="%.1f"),
            "p90": st.column_config.NumberColumn(format="%.1f"),
        },
    )
    by_id = {p["id"]: p for p in shown}
    selected = st.selectbox(
        "Propuesta", list(by_id), format_func=lambda i: pr.proposal_label(by_id[i]), key="sel"
    )
    p = by_id[selected]
    st.subheader(f"Propuesta #{p['id']} · tienda {p['tienda']} · SKU {p['sku']}")
    left, right = st.columns([3, 2])
    with left:
        render_numbers(p)
    with right:
        render_explanation(client, p)
        render_decision(client, p)


# --- Impacto --------------------------------------------------------------------------


def frontier_chart(points: list[JSON]) -> alt.LayerChart:
    df = pd.DataFrame(points)
    x = alt.X("avg_inventory_mxn:Q", title="Inventario promedio (MXN)", scale=alt.Scale(zero=False))
    y = alt.Y(
        "fill_rate:Q", title="Fill rate", axis=alt.Axis(format="%"), scale=alt.Scale(zero=False)
    )
    color = alt.Color(
        "politica:N",
        title="Política",
        scale=alt.Scale(domain=["modelo", "baseline"], range=["#1f77b4", "#9e9e9e"]),
    )
    tooltip = [
        alt.Tooltip("politica:N", title="política"),
        alt.Tooltip("label:N", title="punto"),
        alt.Tooltip("avg_inventory_mxn:Q", title="inventario MXN", format=",.0f"),
        alt.Tooltip("fill_rate:Q", title="fill rate", format=".1%"),
        alt.Tooltip("total_cost_mxn:Q", title="costo total MXN", format=",.0f"),
    ]
    base = alt.Chart(df).encode(x=x, y=y, color=color)
    lines = base.mark_line(point=True).encode(order="param:Q", tooltip=tooltip)
    labels = base.mark_text(dy=-10, fontSize=11).encode(text="label:N")
    hi = (
        alt.Chart(df[df["destacado"]])
        .mark_point(size=320, shape="diamond", filled=True, color="#d62728")
        .encode(x=x, y=y, tooltip=tooltip)
    )
    return (lines + labels + hi).properties(height=420)


def render_impact(client: ReabastoClient) -> None:
    try:
        impact = client.impact()
    except ApiError as exc:
        if exc.status_code == 404:
            st.info(exc.message)
            return
        raise
    summary, frontier = impact["summary"], impact["frontier"]
    highlight = summary.get("comparison_point")
    st.header(summary.get("headline", "Impacto"))
    total = summary.get("total", {})
    c = st.columns(4)
    change = total.get("change_pct")
    c[0].metric("Cambio de inventario", "—" if change is None else f"{change:+.1f}%")
    c[1].metric("Fill rate del modelo", pr.pct(total.get("fill_rate")))
    c[2].metric("Inventario modelo", pr.mxn(total.get("model_inventory_mxn")))
    c[3].metric(
        "Inventario baseline (mismo fill rate)", pr.mxn(total.get("baseline_inventory_mxn"))
    )
    st.caption(
        f"Punto de comparación: {highlight}. El baseline se interpola sobre su curva al mismo "
        "fill rate; inventario valuado a costo."
    )
    families = pr.family_rows(summary)
    if families:
        st.markdown("#### Por familia")
        st.dataframe(
            pd.DataFrame(families),
            hide_index=True,
            column_config={
                "fill_rate": st.column_config.NumberColumn(format="percent"),
                "inventario_modelo_mxn": st.column_config.NumberColumn(format="dollar"),
                "inventario_baseline_mxn": st.column_config.NumberColumn(format="dollar"),
                "diferencia_mxn": st.column_config.NumberColumn(format="dollar"),
                "cambio_pct": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )
    st.markdown("#### Frontera inventario vs fill rate")
    if not frontier:
        st.info("La API no devolvió la frontera (frontier.parquet).")
        return
    options = sorted({r["family"] for r in frontier}, key=lambda f: (f != "total", f))
    family = st.selectbox("Familia", options, key="impact_family")
    points = pr.frontier_points(frontier, family, highlight)
    if not points:
        st.info("Sin puntos para esta familia.")
        return
    st.altair_chart(frontier_chart(points), width="stretch")
    st.caption(
        f"Rombo rojo: punto {highlight} del modelo (nivel de servicio usado en las propuestas). "
        "Más arriba y a la izquierda es mejor."
    )


# --- Calidad --------------------------------------------------------------------------


def render_ingest_result(result: JSON) -> None:
    accepted = result["status"] == "accepted"
    msg = (
        f"Carga #{result['id']} {result['filename']} ({result.get('fecha') or 'sin fecha'}): "
        f"{'aceptada' if accepted else 'rechazada'} · score {result['score']:.2f} · "
        f"{result['rows']} filas."
    )
    (st.success if accepted else st.error)(msg)
    if result.get("duplicate"):
        st.info(
            "El archivo ya se había recibido (mismo SHA-256); se muestra el resultado guardado."
        )
    for reason in result.get("reasons", []):
        st.markdown(f"- {reason}")
    if result.get("report"):
        st.dataframe(pd.DataFrame(result["report"]), hide_index=True)


def render_quality(client: ReabastoClient, loads: list[JSON]) -> None:
    st.markdown("#### Enviar export de ventas (CSV tipo SAP)")
    with st.form("ingest_form", clear_on_submit=True):
        upload = st.file_uploader("Archivo CSV", type=["csv"])
        submitted = st.form_submit_button("Enviar a la API", type="primary")
    if submitted:
        if upload is None:
            st.error("Elige un archivo CSV primero.")
        else:
            with st.spinner("Validando la carga..."):
                st.session_state["last_ingest"] = client.ingest(upload.name, upload.getvalue())
            st.rerun()
    if "last_ingest" in st.session_state:
        render_ingest_result(st.session_state["last_ingest"])

    st.markdown("#### Historial de cargas")
    if not loads:
        st.info("Todavía no hay cargas.")
        return
    accepted = sum(1 for x in loads if x["status"] == "accepted")
    c = st.columns(3)
    c[0].metric("Cargas", len(loads))
    c[1].metric("Aceptadas", accepted)
    c[2].metric("Rechazadas", len(loads) - accepted)
    st.dataframe(
        pd.DataFrame(pr.load_rows(loads)),
        hide_index=True,
        column_config={"score": st.column_config.ProgressColumn(min_value=0, max_value=1)},
    )
    by_id = {x["id"]: x for x in loads}
    chosen = st.selectbox(
        "Detalle de reglas de la carga",
        list(by_id),
        format_func=lambda i: f"#{i} · {by_id[i]['filename']}",
        key="load_detail",
    )
    st.dataframe(pd.DataFrame(by_id[chosen]["report"]), hide_index=True)


# --- LLM ------------------------------------------------------------------------------


def render_llm(client: ReabastoClient, day: date) -> None:
    only_day = st.toggle(f"Solo {day:%Y-%m-%d}", value=False, key="llm_only_day")
    s = client.llm_stats(day if only_day else None)
    if not s["explanations"] and not s["calls"]:
        st.info("Todavía no hay explicaciones registradas.")
        return
    c = st.columns(4)
    c[0].metric("Explicaciones", s["explanations"])
    c[1].metric("Llamadas al modelo", s["calls"])
    c[2].metric(
        "Guardrail al primer intento",
        pr.pct(s["first_pass_guardrail_rate"]),
        help="Primeros intentos cuyas cifras pasaron el guardrail numérico.",
    )
    c[3].metric(
        "Errores de formato",
        pr.pct(s["format_error_rate"]),
        help="Llamadas con salida no parseable o error de transporte.",
    )
    c = st.columns(4)
    c[0].metric("Tasa de reintento", pr.pct(s["retry_rate"]))
    c[1].metric("Tasa de fallback", pr.pct(s["fallback_rate"]))
    c[2].metric("Latencia p50", pr.seconds(s["latency"]["p50_s"]))
    c[3].metric("Latencia p95", pr.seconds(s["latency"]["p95_s"]))
    st.caption(f"ok {s['ok']} · reintentadas {s['retried']} · fallback {s['fallback']}")
    st.markdown("#### Uso por modelo")
    if s["by_model"]:
        st.dataframe(
            pd.DataFrame(s["by_model"]),
            hide_index=True,
            column_config={"mean_latency_s": st.column_config.NumberColumn(format="%.2f s")},
        )
    st.caption(
        "Costo: el modelo local (Ollama) no tiene costo por token; con Bedrock, multiplica los "
        "tokens por el precio del modelo."
    )


# --- page -----------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="Reabasto AI", layout="wide")
    st.title("Reabasto AI · aprobación de pedidos")
    client = get_client()
    try:
        health = client.health()
        loads = client.loads(limit=100)  # also proves the API key works
    except ApiUnavailableError as exc:
        st.error(exc.message)
        st.stop()
    except ApiError as exc:
        show_api_error(exc)
        st.stop()

    with st.sidebar:
        st.markdown(f"API: `{client.base_url}`")
        st.caption(f"Conectada · esquema v{health['schema_version']}")
        day = st.date_input("Fecha del plan", value=default_day(loads), key="day")
        if st.session_state.get("order_export") is not None and (
            st.session_state.get("_export_day") != day
        ):
            st.session_state.pop("order_export")
        st.session_state["_export_day"] = day
        if st.button("Recargar"):
            st.rerun()

    show_flashes()
    names = ["Propuestas", "Impacto", "Calidad", "LLM"]
    requested = st.query_params.get("tab")  # deep link, e.g. ?tab=Impacto
    tabs = st.tabs(names, default=requested if requested in names else None)
    with tabs[0]:
        guarded(render_proposals, client, day)
    with tabs[1]:
        guarded(render_impact, client)
    with tabs[2]:
        guarded(render_quality, client, loads)
    with tabs[3]:
        guarded(render_llm, client, day)


main()
