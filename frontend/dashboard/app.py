#!/usr/bin/env python3
"""
DBOptima Streamlit dashboard.

Reads data from the FastAPI backend. The API key comes from the
DBOPTIMA_API_KEY environment variable or from the sidebar field.
"""

import os
from datetime import datetime
import requests
import streamlit as st
import plotly.graph_objects as go

DEFAULT_API_URL = os.getenv("DBOPTIMA_API_URL", "http://127.0.0.1:8000/api/v1")

st.set_page_config(
    page_title="DBOptima Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)


def api_headers(api_key):
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def make_api_request(api_url, endpoint, api_key, timeout=5):
    """GET an API endpoint. Returns parsed JSON or None on any error."""
    try:
        res = requests.get(f"{api_url.rstrip('/')}/{endpoint}", headers=api_headers(api_key), timeout=timeout)
        res.raise_for_status()
        return res.json()
    except Exception:
        return None


def check_api_health(api_url):
    try:
        return requests.get(f"{api_url.rstrip('/')}/health", timeout=5).status_code == 200
    except Exception:
        return False


def metric_card(title, value):
    st.markdown(
        f"""
        <div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);
                    border-radius:14px;padding:1.2rem 1.4rem;">
            <div style="font-size:0.8rem;letter-spacing:0.18em;text-transform:uppercase;opacity:0.6;">{title}</div>
            <div style="font-size:2.2rem;font-weight:600;margin-top:6px;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def gauge(value, title, color):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={"text": title},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 60], "color": "#374151"},
                {"range": [60, 85], "color": "#b59f3b"},
                {"range": [85, 100], "color": "#b91c1c"},
            ],
        },
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def sidebar():
    st.sidebar.header("Connection")
    api_url = st.sidebar.text_input("API URL", value=DEFAULT_API_URL)
    env_key = os.getenv("DBOPTIMA_API_KEY", "")
    api_key = st.sidebar.text_input(
        "API key",
        value=env_key,
        type="password",
        help="Sent as Authorization: Bearer <key>. Defaults to the DBOPTIMA_API_KEY environment variable.",
    )
    st.sidebar.caption("Start the API with: uvicorn app.main:app --port 8000")
    return api_url, api_key.strip()


def display_metrics(api_url, api_key):
    data = make_api_request(api_url, "metrics", api_key)
    if not data:
        st.error("No data from backend API. Check the API URL and API key in the sidebar.")
        return
    if data.get("status") != "success" or not isinstance(data.get("data"), dict):
        st.error(f"Backend returned: {data.get('status', 'unknown')} ({data.get('error', 'no details')})")
        return

    system = data["data"].get("system_metrics") or {}
    cpu = system.get("cpu_percent")
    mem = system.get("memory_percent")
    disk = system.get("disk_percent")
    conn = system.get("connections")
    qps = system.get("queries_per_second")
    slow = system.get("slow_queries")

    if cpu is None or mem is None or disk is None:
        st.error("Incomplete system metrics from backend")
        return

    st.subheader("Key performance indicators")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("CPU usage", f"{cpu:.1f}%")
    with c2:
        metric_card("Memory", f"{mem:.1f}%")
    with c3:
        metric_card("Disk", f"{disk:.1f}%")
    with c4:
        metric_card("Connections", str(conn))

    st.subheader("Resource utilization")
    g1, g2, g3 = st.columns(3)
    g1.plotly_chart(gauge(cpu, "CPU", "#3b82f6"), use_container_width=True)
    g2.plotly_chart(gauge(mem, "Memory", "#10b981"), use_container_width=True)
    g3.plotly_chart(gauge(disk, "Disk", "#f59e0b"), use_container_width=True)

    st.subheader("Database activity")
    c1, c2, c3 = st.columns(3)
    c1.metric("Queries/sec", f"{float(qps or 0):.1f}")
    c2.metric("Slow queries", slow)
    c3.metric("Active sessions", conn)

    st.subheader("System overview")
    fig = go.Figure(go.Bar(
        x=["CPU", "Memory", "Disk"],
        y=[cpu, mem, disk],
        marker_color=["#3b82f6", "#10b981", "#f59e0b"],
    ))
    fig.update_layout(yaxis_range=[0, 100], height=300, margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("System health")
    if cpu > 80:
        st.error(f"High CPU usage: {cpu:.1f}%")
    elif mem > 85:
        st.error(f"High memory usage: {mem:.1f}%")
    elif disk > 90:
        st.error(f"Disk critical: {disk:.1f}%")
    else:
        st.success("System operating normally")


def display_ml(api_url, api_key):
    data = make_api_request(api_url, "predictions", api_key)
    if not data:
        st.error("No ML data from backend. Check the API URL and API key in the sidebar.")
        return
    if data.get("status") != "success" or not isinstance(data.get("data"), dict):
        st.warning(f"Predictions unavailable: {data.get('status', 'unknown')} ({data.get('error', 'no details')})")
        return

    preds = data["data"].get("predictions") or {}
    if not preds:
        st.warning("No predictions returned. Train the models with: python -m app.ml.train")
        return

    st.subheader("Predicted resource usage")
    cols = st.columns(3)
    for col, (resource, label) in zip(cols, [("cpu_usage", "CPU"), ("memory_usage", "Memory"), ("disk_usage", "Disk")]):
        pred = preds.get(resource) or {}
        value = pred.get("predicted_usage")
        with col:
            if value is None:
                st.metric(f"Predicted {label}", "n/a")
            else:
                st.metric(f"Predicted {label}", f"{float(value):.1f}%", pred.get("trend"))

    st.subheader("Model confidence")
    cols = st.columns(3)
    for col, (resource, label) in zip(cols, [("cpu_usage", "CPU"), ("memory_usage", "Memory"), ("disk_usage", "Disk")]):
        pred = preds.get(resource) or {}
        confidence = pred.get("confidence")
        with col:
            if confidence is not None:
                st.metric(f"{label} model", f"{float(confidence) * 100:.1f}%")
    st.caption("Confidence is the holdout R2 of the model, clipped to 0..1.")


def display_recommendations(api_url, api_key):
    data = make_api_request(api_url, "recommendations/indexes", api_key)
    if not data:
        st.error("No recommendations from backend. Check the API URL and API key in the sidebar.")
        return
    if data.get("status") != "success":
        st.error(f"Recommendations unavailable: {data.get('status', 'unknown')}")
        return

    # The API returns a list in "data".
    recs = data.get("data")
    if not isinstance(recs, list):
        st.error("Invalid recommendation data format")
        return

    if not recs:
        st.info("No recommendations available.")
        return

    st.subheader("Recommendations")
    for r in recs:
        if not isinstance(r, dict):
            continue
        title = f"{r.get('type', 'Recommendation')} - {r.get('priority', 'unknown')}"
        with st.expander(title):
            st.write("**Priority:**", r.get("priority", "unknown"))
            st.write("**Reason:**", r.get("reason", "No reason provided"))
            if r.get("action"):
                st.write("**Action:**", r["action"])
            if r.get("sql_statement"):
                st.write("**SQL statement:**")
                st.code(r["sql_statement"])


def display_api(api_url, api_key):
    st.subheader("API connection status")
    endpoints = [
        ("Health (public)", "health", False),
        ("Metrics", "metrics", True),
        ("ML predictions", "predictions", True),
        ("Recommendations", "recommendations/indexes", True),
    ]
    for name, endpoint, needs_key in endpoints:
        if needs_key:
            data = make_api_request(api_url, endpoint, api_key)
        else:
            data = make_api_request(api_url, endpoint, "")
        if data:
            st.success(f"**{name}**: connected")
        else:
            st.error(f"**{name}**: failed")

    st.subheader("Configuration")
    col1, col2 = st.columns(2)
    col1.metric("API URL", api_url)
    col2.metric("API key set", "yes" if api_key else "no")


def main():
    api_url, api_key = sidebar()

    st.title("DBOptima Dashboard")
    st.warning(
        "SYNTHETIC DEMO DATA: the seeded database and the demo series are generated "
        "synthetic values, not measurements from a real database server."
    )
    st.caption(f"Last sync: {datetime.now().strftime('%A, %d %b %Y %H:%M:%S')}")

    api_ok = check_api_health(api_url)
    if not api_ok:
        st.error("The backend API is not reachable. Start it with: uvicorn app.main:app --port 8000")
        return
    st.success("API online")

    tab1, tab2, tab3, tab4 = st.tabs(["Metrics", "ML", "Recommendations", "API"])
    with tab1:
        display_metrics(api_url, api_key)
    with tab2:
        display_ml(api_url, api_key)
    with tab3:
        display_recommendations(api_url, api_key)
    with tab4:
        display_api(api_url, api_key)


if __name__ == "__main__":
    main()
