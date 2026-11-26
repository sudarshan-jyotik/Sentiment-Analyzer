import os 
import httpx 
import streamlit as st 
import pandas as pd 
import plotly.express as px
import plotly.graph_objects as go 
from datetime import datetime

API_URL = os.getenv("API_URL","http://localhost:8000")

st.set_page_config(
    page_title="Sentiment Analyzer Dashboard",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card{
        background: #f8f9fa;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #4CAF50;
    }      
    .sentiment-positive { color: #22c55e; font-weight: bold;}
    .sentiment-negative { color: #ef4444; font-weight: bold;}
    .sentiment-neutral { color: #94a3b8; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    days = st.slider("Analytics period (days)",1,30,7)

    st.markdown("---")
    st.markdown("**API Status**")

    try:
        r = httpx.get(f"{API_URL}/api/v1/health",timeout=3)
        health = r.json()
        if health["model_loaded"]:
            st.success(f"API Online ✓\nDevice: {health['device']}")
        else:
            st.warning("API running but model not loaded ")
    except Exception:
        st.error("API Offline ✗\nStart uvicorn first")

    st.markdown("---")
    if st.button("🔄 Refresh dashboard"):
        st.rerun()

    auto_refresh = st.checkbox("Auto-refresh every 30s")
    if auto_refresh:
        import time
        time.sleep(30)
        st.rerun()

st.title("💬 Multilingual Sentiment & Intent Analyzer")
st.markdown("Real-time analytics powered by fine-tuned **mBERT** - 100+ languages")
st.markdown("---")

st.subheader("🔍 Try it live")

col_input,col_btn = st.columns([4,1])
with col_input:
    demo_text = st.text_area(
        "Enter text in any language:",
        value="This product is absolutely amazing! Best purchase ever.",
        height=80,
        label_visibility="collapsed",
    )
with col_btn:
    st.markdown("<br>",unsafe_allow_html=True)
    analyze_clicked = st.button("Analyze ▶",use_container_width=True , type="primary")

if analyze_clicked and demo_text.strip():
    try:
        with st.spinner("Analyzing..."):
            r = httpx.post(
                f"{API_URL}/api/v1/analyze",
                json={"text": demo_text},
                timeout=30,
            )
            r.raise_for_status()
            res = r.json()["result"]
            proc_ms = r.json()["processing_time_ms"]

            r1,r2,r3,r4 = st.columns(4)
            sentiment_color = {
                "positive": "normal",
                "neutral": "off",
                "negative": "inverse",

            }.get(res["sentiment"],"normal")

            r1.metric("Sentiment",res["sentiment"].title(),
                      f"{res['sentiment_confidence']*100:.1f}% confidence")
            r2.metric("Intent", res["intent"].title(),
                      f"{res['intent_confidence']*100:.1f}% confidence")
            r3.metric("Language", res["language"] or "unknown")
            r4.metric("Speed", f"{proc_ms: .0f}ms")

            c1 , c2 = st.columns(2)
            with c1:
                s_scores = res["sentiment_scores"]
                fig = go.Figure(go.Bar(
                    x = list(s_scores.values()),
                    y=list(s_scores.keys()),
                    orientation="h",
                    marker_color=["#ef4444", "#94a3b8", "#22c55e"],
                    text=[f"{v*100:.1f}%" for v in s_scores.values()],
                    textposition="outside",
                ))
                fig.update_layout(
                    title="Sentiment scores",
                    height=180,
                    margin=dict(l=0,r=40,t=30,b=0),
                    xaxis=dict(range=[0,1],showticklabels=False),
                    showlegend=False,

                )
                st.plotly_chart(fig,use_container_width=True)

            with c2:
                i_scores = res["intent_scores"]
                fig = go.Figure(go.Bar(
                    x=list(i_scores.values()),
                    y=list(i_scores.keys()),
                    orientation="h",
                    marker_color=["#7F77DD", "#378ADD", "#1D9E75", "#BA7517"],
                    text=[f"{v*100:.1f}%" for v in i_scores.values()],
                    textposition="outside",
                ))
                fig.update_layout(
                    title="Intent scores",
                    height=180,
                    margin=dict(l=0, r=40, t=30, b=0),
                    xaxis=dict(range=[0, 1], showticklabels=False),
                    showlegend=False,

                )
                st.plotly_chart(fig, use_container_width=True)

    except httpx.ConnectError:
        st.error("Cannot reach API. Start uvicorn: `cd backend && uvicorn app.main:app --reload --port 8000`")
    except Exception as e:
        st.error(f"Error: {e}")

st.markdown("---")

st.subheader(f"📊 Analytics — last {days} days")

try:
    r = httpx.get(f"{API_URL}/api/v1/analytics?days={days}", timeout=15)
    r.raise_for_status()
    analytics = r.json()

    k1,k2,k3,k4 = st.columns(4)

    k1.metric(
        "Total Analyzed",
        f"{analytics['total_analyzed']:,}",
    )
    k2.metric(
        "Avg Confidence",
        f"{analytics['avg_confidence']*100:.1f}%",
    )
    k3.metric(
        "Languages Seen",
        len(analytics["top_languages"]),
    )
    top_sent = max(
        analytics["sentiment_distribution"],
        key=analytics["sentiment_distribution"].get,
        default="—",
    ) if analytics["sentiment_distribution"] else "—"
    k4.metric("Top Sentiment", top_sent.title())

    st.markdown("<br>",unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Sentiment distribution**")
        sd = analytics["sentiment_distribution"]
        if sd:
            fig = px.pie(
                values=list(sd.values()),
                names=list(sd.keys()),
                color=list(sd.keys()),
                color_discrete_map={
                    "positive": "#22c55e",
                    "neutral":  "#94a3b8",
                    "negative": "#ef4444",
                },
                hole=0.4,
            )
            fig.update_layout(
                showlegend=True,
                height=300,
                margin=dict(t=10, b=10, l=0, r=0),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data yet — make some /analyze calls first")

    with c2:
        st.markdown("**Intent distribution**")
        id_ = analytics["intent_distribution"]
        if id_:
            fig = px.bar(
                x=list(id_.keys()),
                y=list(id_.values()),
                color=list(id_.keys()),
                color_discrete_map={
                    "complaint": "#ef4444",
                    "query":     "#378ADD",
                    "praise":    "#22c55e",
                    "feedback":  "#BA7517",
                },
                labels={"x": "", "y": "Count"},
            )
            fig.update_layout(
                height=300,
                margin=dict(t=10, b=0, l=0, r=0),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data yet")

    with c3:
        st.markdown("**Top languages**")
        lang_df = pd.DataFrame(analytics["top_languages"])
        if not lang_df.empty:
            fig = px.bar(
                lang_df,
                x="count",
                y="language",
                orientation="h",
                color="count",
                color_continuous_scale="Teal",
                labels={"count": "Texts", "language": "Language"},
            )
            fig.update_layout(
                height=300,
                margin=dict(t=10, b=0, l=0, r=0),
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No data yet")

    # ── No data guidance ──────────────────────────────────────────────────
    if analytics["total_analyzed"] == 0:
        st.markdown("---")
        st.info(
            "No analyses logged yet. Use the **Try it live** section above "
            "or call POST /api/v1/analyze a few times to see the charts populate."
        )

except httpx.ConnectError:
    st.warning(
        "Cannot reach API — charts unavailable.\n\n"
        "Start the backend: `cd backend && uvicorn app.main:app --reload --port 8000`"
    )
except Exception as e:
    st.error(f"Analytics error: {e}")

st.markdown("---")
st.caption(
    f"Multilingual Sentiment Analyzer | "
    f"Model: bert-base-multilingual-cased | "
    f"Last updated: {datetime.now().strftime('%H:%M:%S')}"
)

    
