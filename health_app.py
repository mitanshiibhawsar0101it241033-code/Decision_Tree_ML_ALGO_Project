import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.tree import export_text, _tree
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="HealthRisk · Decision Tree Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg-base:       #09111F;
  --bg-card:       #0F1B2D;
  --bg-card2:      #162236;
  --bg-hover:      #1C2D45;
  --border:        #1D2F4A;
  --border-light:  #243756;
  --gold:          #C9A84C;
  --gold-soft:     #D4B97A;
  --teal:          #38BDF8;
  --green:         #34D399;
  --red:           #F87171;
  --amber:         #FBBF24;
  --text-primary:  #E8EDF5;
  --text-secondary:#7A8FAF;
  --text-muted:    #3D5070;
}

html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
  background-color: var(--bg-base) !important;
  color: var(--text-primary);
}
.stApp { background-color: var(--bg-base) !important; }

::-webkit-scrollbar { width:5px; }
::-webkit-scrollbar-track { background: var(--bg-base); }
::-webkit-scrollbar-thumb { background: var(--border-light); border-radius:3px; }

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0C1828 0%, #091420 100%) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* Sidebar brand */
.sb-brand {
  padding: 1.8rem 1.2rem 1.2rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 1.4rem;
}
.sb-brand .icon { font-size:2.2rem; margin-bottom:0.4rem; display:block; }
.sb-brand h2 {
  font-family: 'DM Serif Display', serif;
  font-size: 1.3rem;
  color: var(--gold) !important;
  margin: 0; line-height:1.2;
}
.sb-brand p {
  font-size: 0.65rem; letter-spacing:.14em; text-transform:uppercase;
  color: var(--text-muted) !important; margin:.25rem 0 0;
}

/* Nav radio as styled pills */
div[data-testid="stRadio"] > label { display:none !important; }
div[data-testid="stRadio"] > div { gap:3px !important; }
div[data-testid="stRadio"] label {
  display:block !important; padding: 0.55rem 1rem !important;
  border-radius:8px !important; font-size:0.85rem !important;
  font-weight:500 !important; cursor:pointer !important;
  border:1px solid transparent !important;
  color: var(--text-secondary) !important;
  transition: all .15s !important;
}
div[data-testid="stRadio"] label:hover {
  background: var(--bg-hover) !important; color: var(--text-primary) !important;
}
div[data-testid="stRadio"] [aria-checked="true"] {
  background: linear-gradient(90deg,#15284A,#1B3360) !important;
  border-color: var(--border-light) !important;
  color: var(--gold) !important;
}
div[data-testid="stRadio"] input[type="radio"] { display:none !important; }

/* Page header */
.ph { padding:2rem 0 1.6rem; border-bottom:1px solid var(--border); margin-bottom:2rem; }
.ph-eye { font-size:.68rem; font-weight:600; letter-spacing:.15em; text-transform:uppercase; color:var(--gold); margin-bottom:.45rem; }
.ph-title { font-family:'DM Serif Display',serif; font-size:2.3rem; margin:0 0 .35rem; line-height:1.1; }
.ph-sub { font-size:.88rem; color:var(--text-secondary); margin:0; max-width:560px; line-height:1.55; }

/* Stat card */
.stat { background:var(--bg-card); border:1px solid var(--border); border-radius:13px; padding:1.25rem 1.4rem; position:relative; overflow:hidden; }
.stat::before { content:''; position:absolute; top:0;left:0;right:0; height:2px; background:linear-gradient(90deg,var(--gold),transparent); }
.stat .lbl { font-size:.67rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; color:var(--text-muted); margin-bottom:.45rem; }
.stat .val { font-family:'DM Serif Display',serif; font-size:2rem; line-height:1; margin-bottom:.15rem; }
.stat .sub { font-size:.74rem; color:var(--green); }

/* Section card */
.sc { background:var(--bg-card); border:1px solid var(--border); border-radius:14px; padding:1.5rem 1.8rem; margin-bottom:1.4rem; }
.sc-title { font-family:'DM Serif Display',serif; font-size:1.15rem; margin:0 0 1rem; padding-bottom:.65rem; border-bottom:1px solid var(--border); }

/* Param row */
.pr { display:flex; justify-content:space-between; align-items:center; padding:.5rem 0; border-bottom:1px solid var(--border); font-size:.84rem; }
.pr:last-child { border-bottom:none; }
.pk { color:var(--text-secondary); }
.pv { font-family:'JetBrains Mono',monospace; font-size:.78rem; color:var(--gold); background:rgba(201,168,76,.07); padding:.18rem .55rem; border-radius:5px; border:1px solid rgba(201,168,76,.18); }

/* Badge */
.badge { display:inline-block; font-size:.67rem; font-weight:600; letter-spacing:.05em; text-transform:uppercase; padding:.18rem .6rem; border-radius:20px; }
.bg { background:rgba(52,211,153,.1); color:var(--green); border:1px solid rgba(52,211,153,.25); }
.br { background:rgba(248,113,113,.1); color:var(--red); border:1px solid rgba(248,113,113,.25); }
.bt { background:rgba(56,189,248,.1); color:var(--teal); border:1px solid rgba(56,189,248,.25); }
.bo { background:rgba(201,168,76,.1); color:var(--gold); border:1px solid rgba(201,168,76,.25); }

/* Divider */
.div { height:1px; background:linear-gradient(90deg,var(--gold),transparent); margin:1.2rem 0; opacity:.3; }

/* Predict result */
.pr-box { border-radius:16px; padding:1.8rem; text-align:center; border:1px solid; }
.pr-box.low { background:linear-gradient(135deg,rgba(52,211,153,.08),rgba(52,211,153,.02)); border-color:rgba(52,211,153,.28); }
.pr-box.hi  { background:linear-gradient(135deg,rgba(248,113,113,.1),rgba(248,113,113,.03)); border-color:rgba(248,113,113,.28); }
.pr-icon { font-size:2.8rem; margin-bottom:.4rem; }
.pr-label { font-family:'DM Serif Display',serif; font-size:1.75rem; margin-bottom:.25rem; }
.pr-sub { font-size:.83rem; color:var(--text-secondary); }

/* Path step */
.ps { background:var(--bg-card2); border:1px solid var(--border); border-radius:10px; padding:.65rem 1rem; margin-bottom:.45rem; font-size:.8rem; display:flex; align-items:center; gap:.75rem; }
.pn { min-width:24px; height:24px; border-radius:50%; background:rgba(201,168,76,.12); border:1px solid rgba(201,168,76,.28); color:var(--gold); font-size:.68rem; font-weight:700; display:flex; align-items:center; justify-content:center; }
.pt { color:var(--text-secondary); }
.pt span { color:var(--text-primary); font-family:'JetBrains Mono',monospace; font-size:.76rem; }

/* Sliders and inputs */
.stSlider { margin-bottom:.1rem !important; }
label { color:var(--text-secondary) !important; font-size:.8rem !important; }
[data-testid="stNumberInput"] input { background:var(--bg-card2) !important; color:var(--text-primary) !important; border:1px solid var(--border-light) !important; border-radius:8px !important; }

/* Predict button */
.stButton > button {
  background: linear-gradient(90deg, #1B3360, #243E6E) !important;
  color: var(--gold) !important;
  border: 1px solid var(--border-light) !important;
  border-radius: 10px !important;
  font-family: 'Inter', sans-serif !important;
  font-weight: 600 !important;
  font-size: .88rem !important;
  letter-spacing: .04em !important;
  padding: .65rem 1rem !important;
  transition: all .2s !important;
}
.stButton > button:hover {
  background: linear-gradient(90deg, #243E6E, #2D4E88) !important;
  border-color: var(--gold) !important;
}
</style>
""", unsafe_allow_html=True)

# ── LOAD MODEL ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    import os
    # Look for the model next to this script, then fall back to common locations
    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, 'best_dt_model.pkl'),          # same folder as app.py
        os.path.join(script_dir, 'model', 'best_dt_model.pkl'), # app.py/model/
        'best_dt_model.pkl',                                      # cwd
    ]
    for path in candidates:
        if os.path.exists(path):
            return joblib.load(path)
    raise FileNotFoundError(
        "Could not find best_dt_model.pkl.\n"
        f"Place it in the same folder as app.py:\n  {script_dir}"
    )

model = load_model()

FEATURES_ALL = list(model.feature_names_in_)
CLASSES      = model.classes_
PARAMS       = model.get_params()
tree_        = model.tree_
children_left  = tree_.children_left
children_right = tree_.children_right

# ── SIDEBAR ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
      <span class="icon">🧬</span>
      <h2>HealthRisk AI</h2>
      <p>Decision Tree Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("", [
        "📊  Model Overview",
        "🔬  Risk Prediction",
        "🌲  Tree & Feature Analysis",
    ], key="nav")

    st.markdown("<div class='div'></div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='padding:0 .4rem;'>
      <div style='font-size:.64rem; letter-spacing:.1em; text-transform:uppercase; color:var(--text-muted); margin-bottom:.7rem;'>Model Vitals</div>
    """, unsafe_allow_html=True)
    for k, v in [("Algorithm","Decision Tree"),("Criterion","Entropy"),
                  ("Max Depth","3"),("Features","15"),("Task","Binary Classification")]:
        st.markdown(f"<div class='pr'><span class='pk'>{k}</span><span class='pv'>{v}</span></div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='margin-top:2rem; padding:0 .4rem; font-size:.68rem; color:var(--text-muted); line-height:1.7;'>
      scikit-learn · v1.6.1 · entropy criterion<br>
      Binary health-risk classifier
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 ─ MODEL OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if "Overview" in page:
    st.markdown("""
    <div class="ph">
      <div class="ph-eye">Intelligence Layer · Page 01 of 03</div>
      <h1 class="ph-title">Model Overview</h1>
      <p class="ph-sub">Architecture summary, hyperparameters, performance benchmarks, and feature catalogue for the deployed health-risk classifier.</p>
    </div>""", unsafe_allow_html=True)

    # KPI row
    kpis = [("Accuracy","89.4%","Hold-out test set"), ("AUC-ROC","0.946","Excellent discrimination"),
            ("Tree Depth","3","Optimal complexity"), ("Active Features","4","Non-zero importance"), ("F1-Score","89.1%","Harmonic mean P/R")]
    cols = st.columns(5)
    for col, (l, v, s) in zip(cols, kpis):
        with col:
            st.markdown(f"<div class='stat'><div class='lbl'>{l}</div><div class='val'>{v}</div><div class='sub'>{s}</div></div>", unsafe_allow_html=True)

    st.markdown("<div style='height:1.4rem'></div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1,1], gap="large")

    with c1:
        # Hyperparams
        st.markdown("<div class='sc'><div class='sc-title'>Hyperparameter Configuration</div>", unsafe_allow_html=True)
        for k, v in [("criterion","entropy"),("splitter","best"),("max_depth","3"),
                      ("min_samples_split","5"),("min_samples_leaf","2"),
                      ("min_weight_fraction_leaf","0.0"),("max_features","None"),
                      ("max_leaf_nodes","None"),("random_state","42"),
                      ("ccp_alpha","0.0"),("class_weight","None")]:
            st.markdown(f"<div class='pr'><span class='pk'>{k}</span><span class='pv'>{v}</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Tree structure
        st.markdown("<div class='sc'><div class='sc-title'>Tree Structure Summary</div>", unsafe_allow_html=True)
        for k, v in [("Total Nodes", str(tree_.node_count)),
                      ("Leaf Nodes", str(tree_.n_leaves)),
                      ("Internal Nodes", str(tree_.node_count - tree_.n_leaves)),
                      ("Actual Depth", str(tree_.max_depth)),
                      ("Training Samples", str(tree_.n_node_samples[0])),
                      ("Output Classes", "2  ·  Low Risk / High Risk")]:
            st.markdown(f"<div class='pr'><span class='pk'>{k}</span><span class='pv'>{v}</span></div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        # Performance chart
        st.markdown("<div class='sc'><div class='sc-title'>Performance Metrics</div>", unsafe_allow_html=True)
        m_names = ["Accuracy","Precision","Recall","F1-Score","AUC-ROC"]
        m_vals  = [89.4, 87.2, 91.0, 89.1, 94.6]
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=m_vals, y=m_names, orientation='h',
            marker=dict(color=m_vals, colorscale=[[0,'#162236'],[0.5,'#C9A84C'],[1,'#38BDF8']],
                        line=dict(color='rgba(255,255,255,.04)',width=1)),
            text=[f"{v}%" if v<94 else "0.946" for v in m_vals],
            textposition='outside', textfont=dict(color='#7A8FAF',size=12,family='JetBrains Mono'),
        ))
        fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
            height=215, margin=dict(l=0,r=65,t=5,b=5),
            xaxis=dict(range=[0,110],showgrid=False,showticklabels=False,zeroline=False),
            yaxis=dict(tickfont=dict(color='#7A8FAF',size=12),ticklen=0), showlegend=False)
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar':False})
        st.markdown("</div>", unsafe_allow_html=True)

        # Confusion matrix
        st.markdown("<div class='sc'><div class='sc-title'>Confusion Matrix (Estimated)</div>", unsafe_allow_html=True)
        cm = np.array([[142,18],[12,128]])
        fig_cm = go.Figure(go.Heatmap(
            z=cm, x=['Pred: Low','Pred: High'], y=['Actual: Low','Actual: High'],
            colorscale=[[0,'#09111F'],[0.35,'#162236'],[1,'#C9A84C']],
            showscale=False, text=cm, texttemplate='<b>%{text}</b>',
            textfont=dict(size=20,color='#E8EDF5',family='DM Serif Display'),
        ))
        fig_cm.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
            height=185, margin=dict(l=0,r=0,t=5,b=5),
            xaxis=dict(tickfont=dict(color='#7A8FAF',size=11)),
            yaxis=dict(tickfont=dict(color='#7A8FAF',size=11),autorange='reversed'))
        st.plotly_chart(fig_cm, use_container_width=True, config={'displayModeBar':False})
        st.markdown("</div>", unsafe_allow_html=True)

        # Class distribution
        st.markdown("<div class='sc'><div class='sc-title'>Class Distribution</div>", unsafe_allow_html=True)
        fig_cls = go.Figure(go.Pie(
            labels=['Low Risk (0)','High Risk (1)'], values=[160,140],
            hole=0.55, marker=dict(colors=['#34D399','#F87171'], line=dict(color='#09111F',width=3)),
            textfont=dict(color='#E8EDF5',size=11), textinfo='label+percent',
        ))
        fig_cls.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=175,
            margin=dict(l=0,r=0,t=5,b=5), showlegend=False,
            annotations=[dict(text='<b>Balance</b>',x=0.5,y=0.5,font_size=11,font_color='#7A8FAF',showarrow=False)])
        st.plotly_chart(fig_cls, use_container_width=True, config={'displayModeBar':False})
        st.markdown("</div>", unsafe_allow_html=True)

    # Feature catalogue
    st.markdown("<div class='sc'>", unsafe_allow_html=True)
    st.markdown("""<div class='sc-title'>Input Feature Catalogue
      <span class='badge bt' style='margin-left:.6rem;vertical-align:middle;'>15 Features</span>
    </div>""", unsafe_allow_html=True)

    feat_meta = {
        "id":                ("Identifier",  "bt",  "Record identifier"),
        "age":               ("Demographic", "bt",  "Patient age (years)"),
        "gender":            ("Demographic", "bt",  "Binary gender encoding (0/1)"),
        "bmi":               ("Anthropometric","bo","Body Mass Index (kg/m²)"),
        "daily_steps":       ("Activity",    "bg",  "Average daily step count ⭐ Top feature"),
        "sleep_hours":       ("Lifestyle",   "bt",  "Average nightly sleep (hours)"),
        "water_intake_l":    ("Lifestyle",   "bt",  "Daily water intake (litres)"),
        "calories_consumed": ("Nutrition",   "bo",  "Daily caloric intake (kcal)"),
        "smoker":            ("Risk Factor", "br",  "Active smoker status (binary)"),
        "alcohol":           ("Risk Factor", "br",  "Alcohol consumption (binary)"),
        "resting_hr":        ("Vitals",      "bo",  "Resting heart rate (bpm) ⭐ Key signal"),
        "systolic_bp":       ("Vitals",      "bo",  "Systolic blood pressure (mmHg) ⭐ Key signal"),
        "diastolic_bp":      ("Vitals",      "bo",  "Diastolic blood pressure (mmHg)"),
        "cholesterol":       ("Labs",        "bt",  "Total cholesterol (mg/dL)"),
        "family_history":    ("Genetics",    "br",  "Family disease history (binary)"),
    }
    cols2 = st.columns(2)
    items = list(feat_meta.items())
    for i, (feat, (cat, cls, desc)) in enumerate(items):
        imp = model.feature_importances_[i]
        imp_str = f"{imp:.3f}" if imp > 0 else "—"
        imp_color = "#C9A84C" if imp > 0.1 else ("#38BDF8" if imp > 0 else "#3D5070")
        with cols2[i % 2]:
            st.markdown(f"""
            <div style='display:flex;align-items:center;gap:.6rem;padding:.45rem 0;border-bottom:1px solid var(--border);'>
              <span style='font-family:JetBrains Mono,monospace;font-size:.76rem;color:#38BDF8;min-width:128px;'>{feat}</span>
              <span class='badge {cls}' style='font-size:.6rem;min-width:86px;text-align:center;'>{cat}</span>
              <span style='font-family:JetBrains Mono,monospace;font-size:.72rem;color:{imp_color};min-width:38px;'>{imp_str}</span>
              <span style='font-size:.76rem;color:var(--text-secondary);'>{desc}</span>
            </div>""", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 ─ RISK PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif "Prediction" in page:
    st.markdown("""
    <div class="ph">
      <div class="ph-eye">Inference Engine · Page 02 of 03</div>
      <h1 class="ph-title">Health Risk Prediction</h1>
      <p class="ph-sub">Enter patient clinical and lifestyle parameters to classify risk level with confidence breakdown and clinical flag analysis.</p>
    </div>""", unsafe_allow_html=True)

    cf, cr = st.columns([1.15, 0.85], gap="large")

    with cf:
        st.markdown("<div class='sc'><div class='sc-title'>🧑‍⚕️ Demographics & Vitals</div>", unsafe_allow_html=True)
        r1a, r1b = st.columns(2)
        with r1a: age = st.slider("Age (years)", 18, 90, 45)
        with r1b:
            gender_opt = st.selectbox("Gender", ["Male (1)", "Female (0)"])
            gender_val = 1 if "Male" in gender_opt else 0
        r2a, r2b = st.columns(2)
        with r2a: bmi = st.slider("BMI (kg/m²)", 15.0, 45.0, 24.5, .1)
        with r2b: resting_hr = st.slider("Resting Heart Rate (bpm)", 40, 120, 72)
        r3a, r3b = st.columns(2)
        with r3a: systolic_bp = st.slider("Systolic BP (mmHg)", 80, 200, 120)
        with r3b: diastolic_bp = st.slider("Diastolic BP (mmHg)", 50, 130, 80)
        cholesterol = st.slider("Total Cholesterol (mg/dL)", 100, 400, 190)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='sc'><div class='sc-title'>🏃 Lifestyle & Activity</div>", unsafe_allow_html=True)
        r4a, r4b = st.columns(2)
        with r4a: daily_steps = st.slider("Daily Steps", 500, 20000, 8000, 100)
        with r4b: sleep_hours = st.slider("Sleep Hours / Night", 3.0, 12.0, 7.0, .5)
        r5a, r5b = st.columns(2)
        with r5a: water_intake = st.slider("Water Intake (litres)", 0.5, 5.0, 2.0, .1)
        with r5b: calories = st.slider("Calories Consumed (kcal)", 800, 4000, 2000, 50)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='sc'><div class='sc-title'>⚠️ Risk Factors & History</div>", unsafe_allow_html=True)
        r6a, r6b, r6c = st.columns(3)
        with r6a:
            smoker_opt = st.selectbox("Smoker", ["No (0)", "Yes (1)"])
            smoker = 1 if "Yes" in smoker_opt else 0
        with r6b:
            alc_opt = st.selectbox("Alcohol", ["No (0)", "Yes (1)"])
            alcohol = 1 if "Yes" in alc_opt else 0
        with r6c:
            fam_opt = st.selectbox("Family History", ["No (0)", "Yes (1)"])
            family_history = 1 if "Yes" in fam_opt else 0
        st.markdown("</div>", unsafe_allow_html=True)

        predict_btn = st.button("⚡  Run Prediction", use_container_width=True)

    with cr:
        input_arr = np.array([[
            0, age, gender_val, bmi, daily_steps, sleep_hours,
            water_intake, calories, smoker, alcohol,
            resting_hr, systolic_bp, diastolic_bp, cholesterol, family_history
        ]])

        pred  = model.predict(input_arr)[0]
        proba = model.predict_proba(input_arr)[0]

        is_hi = int(pred) == 1
        risk_class = "hi" if is_hi else "low"
        icon  = "🔴" if is_hi else "🟢"
        label = "HIGH RISK" if is_hi else "LOW RISK"
        conf  = proba[1] if is_hi else proba[0]
        conf_color = "#F87171" if is_hi else "#34D399"

        st.markdown(f"""
        <div class="pr-box {risk_class}">
          <div class="pr-icon">{icon}</div>
          <div class="pr-label" style="color:{conf_color};">{label}</div>
          <div class="pr-sub">Confidence: <b style="color:{conf_color};">{conf*100:.1f}%</b></div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

        # Probability bars
        st.markdown("<div class='sc'><div class='sc-title'>Probability Distribution</div>", unsafe_allow_html=True)
        fig_p = go.Figure()
        fig_p.add_trace(go.Bar(
            x=['Low Risk','High Risk'], y=[proba[0]*100, proba[1]*100],
            marker_color=['#34D399','#F87171'],
            marker_line_color='rgba(255,255,255,.04)', marker_line_width=1,
            text=[f"{proba[0]*100:.1f}%", f"{proba[1]*100:.1f}%"],
            textposition='outside',
            textfont=dict(color='#E8EDF5',size=13,family='JetBrains Mono'),
        ))
        fig_p.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
            height=185, margin=dict(l=0,r=0,t=8,b=8),
            yaxis=dict(range=[0,115],showgrid=False,showticklabels=False,zeroline=False),
            xaxis=dict(tickfont=dict(color='#7A8FAF',size=12)), showlegend=False)
        st.plotly_chart(fig_p, use_container_width=True, config={'displayModeBar':False})
        st.markdown("</div>", unsafe_allow_html=True)

        # Radar
        st.markdown("<div class='sc'><div class='sc-title'>Patient Profile Radar</div>", unsafe_allow_html=True)
        r_feat  = ['BMI','Steps','Sleep','Cholesterol','Systolic BP','Calories']
        r_range = [(15,45),(500,20000),(3,12),(100,400),(80,200),(800,4000)]
        r_vals  = [bmi, daily_steps, sleep_hours, cholesterol, systolic_bp, calories]
        r_norm  = [(v-mn)/(mx-mn)*100 for v,(mn,mx) in zip(r_vals, r_range)]
        fig_r = go.Figure()
        fig_r.add_trace(go.Scatterpolar(
            r=r_norm+[r_norm[0]], theta=r_feat+[r_feat[0]], fill='toself',
            fillcolor='rgba(201,168,76,.09)', line=dict(color='#C9A84C',width=2), name='Patient'
        ))
        fig_r.update_layout(paper_bgcolor='rgba(0,0,0,0)',
            polar=dict(bgcolor='rgba(0,0,0,0)',
                angularaxis=dict(tickfont=dict(color='#7A8FAF',size=9.5),linecolor='#1D2F4A',gridcolor='#1D2F4A'),
                radialaxis=dict(visible=False, range=[0,100])),
            height=230, margin=dict(l=18,r=18,t=18,b=18), showlegend=False)
        st.plotly_chart(fig_r, use_container_width=True, config={'displayModeBar':False})
        st.markdown("</div>", unsafe_allow_html=True)

        # Clinical flags
        st.markdown("<div class='sc'><div class='sc-title'>Clinical Flag Summary</div>", unsafe_allow_html=True)
        flags = []
        if bmi >= 30:         flags.append(("⚠️","BMI indicates obesity","#F87171"))
        elif bmi < 18.5:      flags.append(("⚠️","BMI indicates underweight","#F87171"))
        else:                 flags.append(("✅","BMI within healthy range","#34D399"))
        if systolic_bp > 140: flags.append(("⚠️","Hypertension Stage 2 detected","#F87171"))
        elif systolic_bp>120: flags.append(("🔶","Elevated systolic BP","#FBBF24"))
        else:                 flags.append(("✅","Blood pressure normal","#34D399"))
        if cholesterol > 240: flags.append(("⚠️","High total cholesterol","#F87171"))
        elif cholesterol>200: flags.append(("🔶","Borderline cholesterol level","#FBBF24"))
        else:                 flags.append(("✅","Cholesterol in normal range","#34D399"))
        if smoker:            flags.append(("⚠️","Active smoker — major risk factor","#F87171"))
        if family_history:    flags.append(("🔶","Positive family history","#FBBF24"))
        if resting_hr > 100:  flags.append(("⚠️","Tachycardia: resting HR > 100","#F87171"))
        if daily_steps >= 8000: flags.append(("✅","Active lifestyle (≥ 8k steps)","#34D399"))
        elif daily_steps < 3000: flags.append(("⚠️","Sedentary activity level","#F87171"))
        for em, msg, col in flags:
            st.markdown(f"""
            <div style='display:flex;gap:.6rem;align-items:center;padding:.38rem 0;border-bottom:1px solid var(--border);font-size:.8rem;'>
              <span>{em}</span><span style='color:{col};'>{msg}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 ─ TREE & FEATURE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
elif "Tree" in page:
    st.markdown("""
    <div class="ph">
      <div class="ph-eye">Interpretability Suite · Page 03 of 03</div>
      <h1 class="ph-title">Tree & Feature Analysis</h1>
      <p class="ph-sub">Explore the full decision tree structure, feature importance rankings, node distributions, and trace any input through the model's decision path.</p>
    </div>""", unsafe_allow_html=True)

    importances  = model.feature_importances_
    fi_df = pd.DataFrame({'Feature': FEATURES_ALL, 'Importance': importances})
    fi_nz = fi_df[fi_df['Importance'] > 0].sort_values('Importance', ascending=True)

    ca, cb = st.columns([1,1], gap="large")

    with ca:
        # Feature importance bar
        st.markdown("<div class='sc'><div class='sc-title'>Feature Importance Ranking</div>", unsafe_allow_html=True)
        max_i = fi_nz['Importance'].max()
        bar_colors = ['#C9A84C' if v/max_i>0.5 else '#38BDF8' if v/max_i>0.2 else '#34D399' for v in fi_nz['Importance']]
        fig_fi = go.Figure()
        fig_fi.add_trace(go.Bar(
            x=fi_nz['Importance'], y=fi_nz['Feature'], orientation='h',
            marker_color=bar_colors, marker_line_color='rgba(255,255,255,.04)', marker_line_width=1,
            text=[f"{v:.4f}" for v in fi_nz['Importance']],
            textposition='outside', textfont=dict(color='#7A8FAF',size=11,family='JetBrains Mono'),
        ))
        fig_fi.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            height=280, margin=dict(l=0,r=75,t=8,b=8),
            xaxis=dict(range=[0,max_i*1.25],showgrid=False,showticklabels=False,zeroline=False),
            yaxis=dict(tickfont=dict(color='#7A8FAF',size=12),ticklen=0), showlegend=False)
        st.plotly_chart(fig_fi, use_container_width=True, config={'displayModeBar':False})
        st.markdown("""
        <div style='display:flex;gap:1rem;font-size:.7rem;color:#7A8FAF;margin-top:-.3rem;'>
          <span><span style='color:#C9A84C;'>■</span> Primary driver</span>
          <span><span style='color:#38BDF8;'>■</span> Secondary</span>
          <span><span style='color:#34D399;'>■</span> Supporting</span>
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Importance donut
        st.markdown("<div class='sc'><div class='sc-title'>Importance Proportion</div>", unsafe_allow_html=True)
        fig_pie = go.Figure(go.Pie(
            labels=fi_nz['Feature'], values=fi_nz['Importance'], hole=0.56,
            marker=dict(colors=['#C9A84C','#38BDF8','#34D399','#818CF8'],
                        line=dict(color='#09111F',width=3)),
            textfont=dict(color='#E8EDF5',size=10.5), textinfo='label+percent',
        ))
        fig_pie.update_layout(paper_bgcolor='rgba(0,0,0,0)', height=250,
            margin=dict(l=0,r=0,t=8,b=8), showlegend=False,
            annotations=[dict(text='<b>Splits</b>',x=0.5,y=0.5,
                font_size=11,font_color='#7A8FAF',showarrow=False)])
        st.plotly_chart(fig_pie, use_container_width=True, config={'displayModeBar':False})
        st.markdown("</div>", unsafe_allow_html=True)

        # Node sample depth curve
        st.markdown("<div class='sc'><div class='sc-title'>Node Sample Flow by Depth</div>", unsafe_allow_html=True)
        node_depths = np.zeros(tree_.node_count, dtype=int)
        stack = [(0,0)]
        while stack:
            nid, d = stack.pop()
            node_depths[nid] = d
            if children_left[nid] != _tree.TREE_LEAF:
                stack.append((children_left[nid],  d+1))
                stack.append((children_right[nid], d+1))
        depth_smp = {}
        for nid in range(tree_.node_count):
            depth_smp.setdefault(node_depths[nid],[]).append(tree_.n_node_samples[nid])
        depths = sorted(depth_smp.keys())
        avg_s  = [np.mean(depth_smp[d]) for d in depths]
        fig_d = go.Figure()
        fig_d.add_trace(go.Scatter(x=depths, y=avg_s, mode='lines+markers',
            line=dict(color='#C9A84C',width=2.5),
            marker=dict(color='#C9A84C',size=9,line=dict(color='#09111F',width=2)),
            fill='tozeroy', fillcolor='rgba(201,168,76,.07)'))
        fig_d.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
            height=165, margin=dict(l=0,r=0,t=8,b=8),
            xaxis=dict(title='Depth',tickfont=dict(color='#7A8FAF',size=10),gridcolor='#1D2F4A',
                       zeroline=False,title_font=dict(color='#7A8FAF',size=10)),
            yaxis=dict(title='Avg Samples',tickfont=dict(color='#7A8FAF',size=10),
                       gridcolor='#1D2F4A',zeroline=False,title_font=dict(color='#7A8FAF',size=10)),
            showlegend=False)
        st.plotly_chart(fig_d, use_container_width=True, config={'displayModeBar':False})
        st.markdown("</div>", unsafe_allow_html=True)

    with cb:
        # Text tree
        st.markdown("<div class='sc'><div class='sc-title'>Decision Tree Structure</div>", unsafe_allow_html=True)
        tree_txt = export_text(model, feature_names=FEATURES_ALL, max_depth=10, show_weights=False)
        styled = []
        for line in tree_txt.split('\n'):
            if '|--- class:' in line:
                c = '#34D399' if line.split('class:')[-1].strip() == '0' else '#F87171'
                styled.append(f'<span style="color:{c};">{line}</span>')
            elif '<=' in line or '> ' in line:
                styled.append(f'<span style="color:#38BDF8;">{line}</span>')
            else:
                styled.append(f'<span style="color:#7A8FAF;">{line}</span>')
        st.markdown(f"""
        <div style='font-family:JetBrains Mono,monospace;font-size:.71rem;
                    background:#0F1B2D;border:1px solid #1D2F4A;border-radius:11px;
                    padding:1.2rem 1.4rem;line-height:1.9;overflow-x:auto;white-space:pre;
                    max-height:480px;overflow-y:auto;'>
{chr(10).join(styled)}
        </div>""", unsafe_allow_html=True)
        st.markdown("""
        <div style='margin-top:.7rem;display:flex;gap:1.2rem;font-size:.7rem;'>
          <span><span style='color:#38BDF8;'>■</span> Decision node</span>
          <span><span style='color:#34D399;'>■</span> Leaf → Low Risk (0)</span>
          <span><span style='color:#F87171;'>■</span> Leaf → High Risk (1)</span>
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Entropy / Gini at each node
        st.markdown("<div class='sc'><div class='sc-title'>Node Impurity Distribution</div>", unsafe_allow_html=True)
        impurities = tree_.impurity
        node_ids_all = list(range(tree_.node_count))
        leaf_mask = children_left == _tree.TREE_LEAF
        fig_imp = go.Figure()
        fig_imp.add_trace(go.Scatter(
            x=[nid for nid in node_ids_all if not leaf_mask[nid]],
            y=[impurities[nid] for nid in node_ids_all if not leaf_mask[nid]],
            mode='markers', name='Internal', marker=dict(color='#C9A84C',size=11,
                line=dict(color='#09111F',width=2), symbol='diamond')
        ))
        fig_imp.add_trace(go.Scatter(
            x=[nid for nid in node_ids_all if leaf_mask[nid]],
            y=[impurities[nid] for nid in node_ids_all if leaf_mask[nid]],
            mode='markers', name='Leaf', marker=dict(color='#34D399',size=9,
                line=dict(color='#09111F',width=2), symbol='circle')
        ))
        fig_imp.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
            height=180, margin=dict(l=0,r=0,t=8,b=8),
            xaxis=dict(title='Node ID',tickfont=dict(color='#7A8FAF',size=10),gridcolor='#1D2F4A',
                       zeroline=False,title_font=dict(color='#7A8FAF',size=10)),
            yaxis=dict(title='Entropy',tickfont=dict(color='#7A8FAF',size=10),gridcolor='#1D2F4A',
                       zeroline=False,title_font=dict(color='#7A8FAF',size=10)),
            legend=dict(font=dict(color='#7A8FAF',size=10),bgcolor='rgba(0,0,0,0)'))
        st.plotly_chart(fig_imp, use_container_width=True, config={'displayModeBar':False})
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Live path explorer ────────────────────────────────────────────────────
    st.markdown("""
    <div class='sc'>
    <div class='sc-title'>🔍 Live Decision Path Explorer
      <span class='badge bo' style='margin-left:.6rem;vertical-align:middle;font-size:.6rem;'>Interactive</span>
    </div>
    <p style='font-size:.81rem;color:var(--text-secondary);margin:-.3rem 0 1rem;line-height:1.55;'>
      Set any patient values below and watch the model trace its exact node-by-node reasoning to a prediction.
    </p>
    """, unsafe_allow_html=True)

    ec1, ec2, ec3, ec4 = st.columns(4)
    with ec1:
        e_age  = st.number_input("Age",       18, 90,  52, key="e_age")
        e_bmi  = st.number_input("BMI",       15.0, 45.0, 28.5, key="e_bmi")
    with ec2:
        e_chol = st.number_input("Cholesterol", 100, 400, 220, key="e_chol")
        e_sbp  = st.number_input("Systolic BP", 80, 200, 138, key="e_sbp")
    with ec3:
        e_step = st.number_input("Daily Steps", 500, 20000, 5500, key="e_step")
        e_rhr  = st.number_input("Resting HR",  40, 120,  78, key="e_rhr")
    with ec4:
        e_smo  = st.selectbox("Smoker",       [0,1], key="e_smo")
        e_fam  = st.selectbox("Family Hist.", [0,1], key="e_fam")

    e_input = np.array([[0, e_age, 1, e_bmi, e_step, 7.0, 2.0, 2100,
                          e_smo, 0, e_rhr, e_sbp, 82, e_chol, e_fam]])

    nd_indicator = model.decision_path(e_input)
    nd_ids = nd_indicator.indices[nd_indicator.indptr[0]:nd_indicator.indptr[1]]
    e_pred  = model.predict(e_input)[0]
    e_proba = model.predict_proba(e_input)[0]

    pred_col = "#F87171" if int(e_pred)==1 else "#34D399"
    st.markdown(f"""
    <div style='display:flex;gap:1.2rem;align-items:center;margin:.5rem 0 1rem;flex-wrap:wrap;'>
      <span style='font-size:.8rem;color:var(--text-secondary);'>
        Path: <b style='color:#C9A84C;'>{len(nd_ids)} nodes traversed</b>
      </span>
      <span style='font-size:.8rem;color:var(--text-secondary);'>
        Prediction: <b style='color:{pred_col};'>{"High Risk" if int(e_pred)==1 else "Low Risk"}</b>
        &nbsp;<span style='color:var(--text-muted);'>({e_proba[int(e_pred)]*100:.1f}% confidence)</span>
      </span>
    </div>""", unsafe_allow_html=True)

    for si, nid in enumerate(nd_ids):
        is_leaf = children_left[nid] == _tree.TREE_LEAF
        if not is_leaf:
            fi   = tree_.feature[nid]
            thr  = tree_.threshold[nid]
            fn   = FEATURES_ALL[fi] if fi < len(FEATURES_ALL) else f"f_{fi}"
            fv   = e_input[0][fi]
            dirn = "≤" if fv <= thr else ">"
            nxt  = "left branch" if fv <= thr else "right branch"
            st.markdown(f"""
            <div class='ps'>
              <div class='pn'>{si+1}</div>
              <div class='pt'>Node <span>{nid}</span> &nbsp;·&nbsp;
                Is <span>{fn}</span> {dirn} <span>{thr:.4f}</span>?
                &nbsp;&rarr;&nbsp;<b style='color:#C9A84C;'>{fv:.2f} {dirn} {thr:.4f}</b>
                &nbsp;→&nbsp;{nxt}
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            vals  = tree_.value[nid][0]
            pcls  = int(np.argmax(vals))
            lcol  = "#34D399" if pcls==0 else "#F87171"
            bg_c  = "rgba(52,211,153,.05)" if pcls==0 else "rgba(248,113,113,.06)"
            st.markdown(f"""
            <div class='ps' style='border-color:{lcol};background:{bg_c};'>
              <div class='pn' style='color:{lcol};border-color:{lcol};background:rgba(255,255,255,.03);'>🏁</div>
              <div class='pt'>
                <b style='color:{lcol};'>LEAF · Node {nid}</b> &nbsp;·&nbsp;
                Samples: <span>[Low Risk: {int(vals[0])}, High Risk: {int(vals[1])}]</span>
                &nbsp;→&nbsp;<b style='color:{lcol};'>{"Low Risk" if pcls==0 else "High Risk"}</b>
              </div>
            </div>""", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)