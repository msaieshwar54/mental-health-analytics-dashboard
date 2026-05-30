import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MindScroll Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; background-color: #0a0a0f; color: #e8e4f0; }
#MainMenu, footer, header { visibility: hidden; }
.main .block-container { padding: 1.5rem 2.5rem 3rem; max-width: 1600px; }

.hero {
    background: linear-gradient(135deg, #1a0533 0%, #0d1b3e 50%, #0a1a2e 100%);
    border: 1px solid #2d1b4e; border-radius: 20px; padding: 2.5rem 3rem;
    margin-bottom: 2rem; position: relative; overflow: hidden;
}
.hero::before {
    content: ''; position: absolute; top: -60px; right: -60px;
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(139,92,246,0.25) 0%, transparent 70%);
    border-radius: 50%;
}
.hero h1 {
    font-family: 'Syne', sans-serif; font-size: 2.8rem; font-weight: 800; margin: 0 0 0.4rem;
    background: linear-gradient(90deg, #c084fc, #818cf8, #38bdf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: #94a3b8; font-size: 1.05rem; margin: 0; }

.kpi-card {
    background: linear-gradient(145deg, #12101f, #1a1430); border: 1px solid #2a2050;
    border-radius: 16px; padding: 1.25rem 1.4rem; text-align: center;
    transition: transform .2s, border-color .2s;
}
.kpi-card:hover { transform: translateY(-3px); border-color: #7c3aed; }
.kpi-label { font-size: .72rem; letter-spacing: .12em; text-transform: uppercase; color: #7c6daa; margin-bottom: .4rem; }
.kpi-value { font-family: 'Space Mono', monospace; font-size: 1.9rem; font-weight: 700; color: #c084fc; line-height: 1; }
.kpi-sub { font-size: .78rem; color: #64748b; margin-top: .3rem; }

.section-title {
    font-size: 1.1rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
    color: #818cf8; border-left: 4px solid #7c3aed; padding-left: .75rem; margin: 1.6rem 0 1rem;
}

[data-testid="stSidebar"] { background: #0d0b1a; border-right: 1px solid #1e1b3a; }
.stFileUploader > div { background: #12101f; border: 2px dashed #2d1b4e; border-radius: 14px; color: #94a3b8; }
.stFileUploader > div:hover { border-color: #7c3aed; }

.stTabs [data-baseweb="tab-list"] {
    background: #12101f; border-radius: 12px; padding: 4px; gap: 4px;
    border: 1px solid #1e1b3a; margin-bottom: 1rem;
}
.stTabs [data-baseweb="tab"] { color: #7c6daa; border-radius: 9px; font-weight: 600; font-size: .9rem; padding: .5rem 1.2rem; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #7c3aed, #4f46e5) !important; color: #fff !important; }

[data-testid="stMetric"] { background: #12101f; border: 1px solid #1e1b3a; border-radius: 14px; padding: 1rem 1.2rem; }
[data-testid="stMetricLabel"] { color: #7c6daa !important; font-size: .8rem; }
[data-testid="stMetricValue"] { color: #c084fc !important; font-family: 'Space Mono', monospace; }

hr { border-color: #1e1b3a; }
::-webkit-scrollbar { width: 6px; background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #2d1b4e; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ─── Plotly theme ─────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Syne, sans-serif", color="#94a3b8"),
    title_font=dict(family="Syne, sans-serif", color="#e8e4f0", size=15),
    legend=dict(bgcolor="rgba(18,16,31,0.8)", bordercolor="#2a2050", borderwidth=1, font=dict(color="#94a3b8")),
    xaxis=dict(gridcolor="#1e1b3a", zerolinecolor="#1e1b3a", tickfont=dict(color="#7c6daa")),
    yaxis=dict(gridcolor="#1e1b3a", zerolinecolor="#1e1b3a", tickfont=dict(color="#7c6daa")),
    margin=dict(l=20, r=20, t=45, b=20),
)
PALETTE = ["#c084fc", "#818cf8", "#38bdf8", "#34d399", "#fb923c", "#f472b6", "#facc15"]

def apply_theme(fig, **extra):
    fig.update_layout(**{**PLOTLY_LAYOUT, **extra})
    return fig

# ─── Normalise depression_label → "Yes" / "No" (handles 0/1, bool, strings) ──
def normalise_depression(series: pd.Series) -> pd.Series:
    """Map any encoding of depression_label to the strings 'Yes' / 'No'."""
    s = series.copy()
    # If already string-like, normalise case/whitespace
    if pd.api.types.is_string_dtype(s) or pd.api.types.is_object_dtype(s):
        s = s.astype(str).str.strip().str.lower()
        return s.map(lambda v: "Yes" if v in {"yes", "1", "true", "y"} else "No")
    # Numeric / bool → treat 1/True as Yes
    return s.apply(lambda v: "Yes" if v == 1 or v is True else "No")

# ─── Sample data ──────────────────────────────────────────────────────────────
def generate_sample_data(n: int = 500) -> pd.DataFrame:
    np.random.seed(42)
    platforms = ["Instagram", "TikTok", "YouTube", "Twitter/X", "Facebook", "Snapchat"]
    return pd.DataFrame({
        "age": np.random.randint(13, 35, n),
        "gender": np.random.choice(["Male", "Female", "Non-binary"], n, p=[0.47, 0.47, 0.06]),
        "daily_social_media_hours": np.round(np.random.exponential(3.5, n).clip(0.5, 14), 1),
        "platform_usage": np.random.choice(platforms, n),
        "sleep_hours": np.round(np.random.normal(6.5, 1.2, n).clip(3, 10), 1),
        "screen_time_before_sleep": np.random.randint(0, 4, n),
        "academic_performance": np.random.randint(1, 11, n),
        "physical_activity": np.random.choice(["Low", "Moderate", "High"], n, p=[0.35, 0.40, 0.25]),
        "social_interaction_level": np.random.choice(["Low", "Moderate", "High"], n, p=[0.30, 0.45, 0.25]),
        "stress_level": np.random.randint(1, 11, n),
        "anxiety_level": np.random.randint(1, 11, n),
        "addiction_level": np.random.randint(1, 11, n),
        "depression_label": np.random.choice(["Yes", "No"], n, p=[0.35, 0.65]),
    })

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 MindScroll")
    st.markdown("---")
    uploaded = st.file_uploader("Upload your CSV", type=["csv"])
    st.markdown("---")

    if uploaded:
        df_raw = pd.read_csv(uploaded)
        # ── Normalise depression_label regardless of original encoding ──
        if "depression_label" in df_raw.columns:
            df_raw["depression_label"] = normalise_depression(df_raw["depression_label"])
        else:
            st.warning("Column 'depression_label' not found in CSV.")
            df_raw["depression_label"] = "No"
    else:
        st.info("No file uploaded — showing **sample data**.")
        df_raw = generate_sample_data()

    # ── Filters ───────────────────────────────────────────────────────────────
    st.markdown("#### 🎛️ Filters")

    gender_opts = sorted(df_raw["gender"].dropna().unique().tolist())
    sel_gender = st.multiselect("Gender", gender_opts, default=gender_opts)

    age_min, age_max = int(df_raw["age"].min()), int(df_raw["age"].max())
    sel_age = st.slider("Age range", age_min, age_max, (age_min, age_max))

    platform_opts = sorted(df_raw["platform_usage"].dropna().astype(str).unique().tolist())
    sel_platform = st.multiselect("Platform", platform_opts, default=platform_opts)

    depression_opts = sorted(df_raw["depression_label"].dropna().unique().tolist())
    sel_depression = st.multiselect("Depression label", depression_opts, default=depression_opts)

    st.markdown("---")
    st.caption("MindScroll Analytics v1.1")

# ─── Apply filters ────────────────────────────────────────────────────────────
df = df_raw[
    df_raw["gender"].isin(sel_gender) &
    df_raw["age"].between(*sel_age) &
    df_raw["platform_usage"].astype(str).isin(sel_platform) &
    df_raw["depression_label"].isin(sel_depression)
].copy()

# ─── Helper: depression rate (now safe — always "Yes"/"No") ──────────────────
def dep_rate(series: pd.Series) -> float:
    return (series == "Yes").mean() * 100

# ─── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🧠 MindScroll Analytics</h1>
  <p>Social Media · Mental Health · Behavioural Insights Dashboard</p>
</div>
""", unsafe_allow_html=True)

# ─── KPI strip ────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
kpis = [
    (k1, "Total Records",         f"{len(df):,}",                                    "after filters"),
    (k2, "Avg. Social Media",     f"{df['daily_social_media_hours'].mean():.1f}h",   "per day"),
    (k3, "Avg. Sleep",            f"{df['sleep_hours'].mean():.1f}h",                "per night"),
    (k4, "Avg. Stress Level",     f"{df['stress_level'].mean():.1f}/10",             "self-reported"),
    (k5, "Depression Rate",       f"{dep_rate(df['depression_label']):.1f}%",        "of cohort"),
]
for col, label, val, sub in kpis:
    with col:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{val}</div>
          <div class="kpi-sub">{sub}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "😴 Sleep & Screen", "😰 Mental Health", "📱 Platforms", "🔍 Deep Dive"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 · OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        fig = px.histogram(df, x="age", nbins=20, color_discrete_sequence=[PALETTE[0]],
                           title="Age Distribution", labels={"age": "Age"})
        fig.update_traces(marker_line_width=0, opacity=0.85)
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        gc = df["gender"].value_counts().reset_index()
        gc.columns = ["gender", "count"]
        fig = px.pie(gc, names="gender", values="count", title="Gender Distribution",
                     color_discrete_sequence=PALETTE, hole=0.55)
        fig.update_traces(textfont_color="#e8e4f0")
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        fig = px.box(df, x="gender", y="daily_social_media_hours", color="gender",
                     color_discrete_sequence=PALETTE,
                     title="Daily Social Media Hours by Gender",
                     labels={"daily_social_media_hours": "Hours/Day"})
        fig.update_traces(marker_size=3)
        apply_theme(fig, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        fig = px.violin(df, x="depression_label", y="academic_performance",
                        color="depression_label", color_discrete_sequence=[PALETTE[5], PALETTE[2]],
                        box=True, points="outliers",
                        title="Academic Performance vs Depression",
                        labels={"academic_performance": "Score (1–10)", "depression_label": "Depression"})
        apply_theme(fig, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Physical Activity × Depression</div>', unsafe_allow_html=True)
    pa = df.groupby(["physical_activity", "depression_label"]).size().reset_index(name="count")
    fig = px.bar(pa, x="physical_activity", y="count", color="depression_label",
                 barmode="group", color_discrete_sequence=[PALETTE[5], PALETTE[2]],
                 title="Physical Activity Level vs Depression Label",
                 category_orders={"physical_activity": ["Low", "Moderate", "High"]},
                 labels={"count": "Count", "physical_activity": "Activity Level"})
    apply_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 · SLEEP & SCREEN
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    c1, c2 = st.columns(2)

    with c1:
        fig = px.scatter(df, x="daily_social_media_hours", y="sleep_hours",
                         color="depression_label", opacity=0.65,
                         color_discrete_sequence=[PALETTE[5], PALETTE[2]],
                         title="Social Media Hours vs Sleep",
                         labels={"daily_social_media_hours": "Social Media (h/day)", "sleep_hours": "Sleep (h)"},
                         trendline="ols")
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        sbs = df.groupby("screen_time_before_sleep")["sleep_hours"].mean().reset_index()
        fig = px.bar(sbs, x="screen_time_before_sleep", y="sleep_hours",
                     color="sleep_hours", color_continuous_scale=["#7c3aed", "#38bdf8"],
                     title="Screen Time Before Sleep → Avg Sleep Hours",
                     labels={"screen_time_before_sleep": "Screen Hours Before Sleep", "sleep_hours": "Avg Sleep (h)"})
        fig.update_coloraxes(showscale=False)
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        fig = px.histogram(df, x="sleep_hours", color="depression_label",
                           barmode="overlay", nbins=20, opacity=0.75,
                           color_discrete_sequence=[PALETTE[5], PALETTE[2]],
                           title="Sleep Hours Distribution by Depression",
                           labels={"sleep_hours": "Sleep Hours"})
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        fig = px.box(df, x="screen_time_before_sleep", y="stress_level",
                     color_discrete_sequence=[PALETTE[1]],
                     title="Pre-Sleep Screen Time → Stress Level",
                     labels={"screen_time_before_sleep": "Screen Hours Before Sleep", "stress_level": "Stress (1–10)"})
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Sleep vs Social Media — Density Heatmap</div>', unsafe_allow_html=True)
    df_h = df.copy()
    df_h["sleep_bucket"] = pd.cut(df_h["sleep_hours"], bins=[0,5,6,7,8,12],
                                   labels=["<5h","5–6h","6–7h","7–8h","8h+"])
    df_h["sm_bucket"] = pd.cut(df_h["daily_social_media_hours"], bins=[0,2,4,6,8,15],
                                labels=["0–2h","2–4h","4–6h","6–8h","8h+"])
    heat = df_h.groupby(["sleep_bucket","sm_bucket"]).size().reset_index(name="count")
    heat_pivot = heat.pivot(index="sleep_bucket", columns="sm_bucket", values="count").fillna(0)
    fig = px.imshow(heat_pivot, color_continuous_scale=["#0d1b3e","#7c3aed","#c084fc","#f9a8d4"],
                    title="User Count: Sleep Buckets × Social Media Buckets",
                    labels={"color": "Users"}, aspect="auto")
    apply_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 · MENTAL HEALTH
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    c1, c2 = st.columns(2)

    with c1:
        categories = ["stress_level","anxiety_level","addiction_level","academic_performance"]
        labels_map = {"stress_level":"Stress","anxiety_level":"Anxiety",
                      "addiction_level":"Addiction","academic_performance":"Academic"}
        fig = go.Figure()
        for i, dep in enumerate(df["depression_label"].unique()):
            sub = df[df["depression_label"] == dep]
            vals = [sub[c].mean() for c in categories] + [sub[categories[0]].mean()]
            names = [labels_map[c] for c in categories] + [labels_map[categories[0]]]
            fig.add_trace(go.Scatterpolar(
                r=vals, theta=names, fill="toself", name=str(dep),
                line_color=PALETTE[i % len(PALETTE)], opacity=0.8,
            ))
        apply_theme(fig, polar=dict(
            radialaxis=dict(visible=True, range=[0,10], gridcolor="#1e1b3a", tickfont=dict(color="#7c6daa")),
            angularaxis=dict(gridcolor="#1e1b3a"), bgcolor="rgba(0,0,0,0)",
        ), title="Avg Mental Health Scores by Depression")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        num_cols = ["daily_social_media_hours","sleep_hours","screen_time_before_sleep",
                    "academic_performance","stress_level","anxiety_level","addiction_level"]
        corr = df[num_cols].corr()
        fig = px.imshow(corr.round(2),
                        color_continuous_scale=["#0d1b3e","#2d1b4e","#7c3aed","#c084fc","#f9a8d4"],
                        zmin=-1, zmax=1, text_auto=True, title="Feature Correlation Matrix", aspect="auto")
        fig.update_traces(textfont_size=10, textfont_color="#e8e4f0")
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        fig = px.scatter(df, x="anxiety_level", y="stress_level",
                         color="addiction_level", size="daily_social_media_hours",
                         color_continuous_scale=["#0d1b3e","#7c3aed","#f9a8d4"],
                         title="Anxiety vs Stress (size=SM hours, color=Addiction)",
                         labels={"anxiety_level":"Anxiety (1–10)","stress_level":"Stress (1–10)"}, opacity=0.7)
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        si = df.groupby(["social_interaction_level","depression_label"]).size().reset_index(name="count")
        fig = px.bar(si, x="social_interaction_level", y="count", color="depression_label",
                     barmode="stack", color_discrete_sequence=[PALETTE[5], PALETTE[2]],
                     title="Social Interaction Level vs Depression",
                     category_orders={"social_interaction_level":["Low","Moderate","High"]},
                     labels={"count":"Count","social_interaction_level":"Social Interaction"})
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Mental Health Score Distributions</div>', unsafe_allow_html=True)
    c5, c6, c7 = st.columns(3)
    for col_name, label, c in [
        ("stress_level","Stress Level",c5),
        ("anxiety_level","Anxiety Level",c6),
        ("addiction_level","Addiction Level",c7),
    ]:
        with c:
            fig = px.histogram(df, x=col_name, color="depression_label",
                               barmode="overlay", nbins=10, opacity=0.75,
                               color_discrete_sequence=[PALETTE[5], PALETTE[2]],
                               title=label, labels={col_name: label})
            apply_theme(fig, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 · PLATFORMS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    c1, c2 = st.columns(2)

    with c1:
        pc = df["platform_usage"].value_counts().reset_index()
        pc.columns = ["platform","count"]
        fig = px.bar(pc, x="count", y="platform", orientation="h",
                     color="count", color_continuous_scale=["#2d1b4e","#7c3aed","#c084fc"],
                     title="Platform Popularity", labels={"count":"Users","platform":"Platform"})
        fig.update_coloraxes(showscale=False)
        apply_theme(fig, yaxis=dict(gridcolor="#1e1b3a", tickfont=dict(color="#7c6daa"), autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        pm = df.groupby("platform_usage")["daily_social_media_hours"].mean().reset_index()
        pm.columns = ["platform","avg_hours"]
        fig = px.bar(pm.sort_values("avg_hours", ascending=False), x="platform", y="avg_hours",
                     color="avg_hours", color_continuous_scale=["#2d1b4e","#7c3aed","#38bdf8"],
                     title="Avg Daily Hours by Platform",
                     labels={"avg_hours":"Avg Hours/Day","platform":"Platform"})
        fig.update_coloraxes(showscale=False)
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        pm2 = df.groupby("platform_usage")[["stress_level","anxiety_level","addiction_level"]].mean().reset_index()
        fig = px.bar(pm2.melt(id_vars="platform_usage"), x="platform_usage", y="value", color="variable",
                     barmode="group", color_discrete_sequence=PALETTE,
                     title="Mental Health Scores by Platform",
                     labels={"value":"Avg Score (1–10)","platform_usage":"Platform","variable":"Metric"})
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        # Safe: depression_label is always "Yes"/"No" now
        dep_platform = (
            df.groupby("platform_usage")["depression_label"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .reset_index()
        )
        dep_platform.columns = ["platform","depression_pct"]
        fig = px.bar(dep_platform.sort_values("depression_pct", ascending=False),
                     x="platform", y="depression_pct", color="depression_pct",
                     color_continuous_scale=["#0d1b3e","#7c3aed","#f472b6"],
                     title="Depression Rate (%) by Platform",
                     labels={"depression_pct":"Depression %","platform":"Platform"})
        fig.update_coloraxes(showscale=False)
        apply_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Platform Usage × Sleep Hours (Avg)</div>', unsafe_allow_html=True)
    df["age_group"] = pd.cut(df["age"], bins=[0,17,24,34,100], labels=["<18","18–24","25–34","35+"])
    heat2 = df.groupby(["platform_usage","age_group"])["sleep_hours"].mean().unstack().round(1)
    fig = px.imshow(heat2, color_continuous_scale=["#7c3aed","#1e1b3a","#38bdf8"],
                    text_auto=True, title="Avg Sleep Hours: Platform × Age Group",
                    labels={"color":"Avg Sleep (h)"}, aspect="auto")
    fig.update_traces(textfont_size=12, textfont_color="#e8e4f0")
    apply_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 · DEEP DIVE
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-title">Custom Scatter Explorer</div>', unsafe_allow_html=True)
    numeric_cols = ["age","daily_social_media_hours","sleep_hours","screen_time_before_sleep",
                    "academic_performance","stress_level","anxiety_level","addiction_level"]
    cat_cols = ["gender","platform_usage","physical_activity","social_interaction_level","depression_label"]

    cc1, cc2, cc3, cc4 = st.columns(4)
    x_col     = cc1.selectbox("X axis",   numeric_cols, index=0)
    y_col     = cc2.selectbox("Y axis",   numeric_cols, index=2)
    color_col = cc3.selectbox("Color by", cat_cols,     index=4)
    size_col  = cc4.selectbox("Size by",  numeric_cols, index=4)

    fig = px.scatter(df, x=x_col, y=y_col, color=color_col, size=size_col,
                     opacity=0.7, color_discrete_sequence=PALETTE,
                     title=f"{y_col} vs {x_col}",
                     hover_data=cat_cols + numeric_cols, trendline="ols")
    apply_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Parallel Coordinates — Multi-Metric View</div>', unsafe_allow_html=True)
    df_pc = df.copy()
    # Safe: depression_label is normalised to "Yes"/"No"
    df_pc["dep_num"] = (df_pc["depression_label"] == "Yes").astype(int)
    fig = go.Figure(data=go.Parcoords(
        line=dict(
            color=df_pc["dep_num"],
            colorscale=[[0,"#38bdf8"],[1,"#f472b6"]],
            showscale=True,
            colorbar=dict(title="Depression", tickvals=[0,1], ticktext=["No","Yes"],
                          tickfont=dict(color="#94a3b8")),
        ),
        dimensions=[
            dict(range=[df_pc[c].min(), df_pc[c].max()],
                 label=c.replace("_"," ").title(), values=df_pc[c])
            for c in ["daily_social_media_hours","sleep_hours","stress_level",
                      "anxiety_level","addiction_level","academic_performance"]
        ],
        unselected=dict(line=dict(opacity=0.05)),
    ))
    apply_theme(fig, title="Parallel Coordinates: Key Metrics (pink=Depressed)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Filtered Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(200), use_container_width=True, height=320)
    st.caption(f"Showing up to 200 of {len(df):,} filtered records")

    csv_out = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Filtered Data", csv_out,
                       file_name="filtered_mindscroll_data.csv", mime="text/csv")
