import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               VotingClassifier, StackingClassifier, AdaBoostClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score,
                              precision_score, recall_score, confusion_matrix, roc_curve)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hybrid Ensemble Learning — Breast Cancer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8fafc; }
    .stMetric { background: white; border-radius: 10px; padding: 12px; border: 1px solid #e2e8f0; }
    .metric-card { background: white; border-radius: 12px; padding: 20px;
                   border-left: 4px solid #1e3a8a; box-shadow: 0 2px 8px rgba(0,0,0,0.06); margin-bottom: 12px; }
    .prediction-malignant { background: #fef2f2; border-radius: 12px; padding: 24px;
                             border: 2px solid #ef4444; text-align: center; }
    .prediction-benign { background: #f0fdf4; border-radius: 12px; padding: 24px;
                          border: 2px solid #22c55e; text-align: center; }
    .section-header { color: #1e3a8a; font-size: 1.4rem; font-weight: 700;
                      border-bottom: 2px solid #dbeafe; padding-bottom: 8px; margin-bottom: 20px; }
    div[data-testid="stSidebar"] { background: #0d1b4b; }
    div[data-testid="stSidebar"] .stMarkdown, div[data-testid="stSidebar"] label,
    div[data-testid="stSidebar"] .stSelectbox label { color: white !important; }
</style>
""", unsafe_allow_html=True)

# ── Train models (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_and_train():
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    SEED = 42
    base_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=SEED),
        "Naive Bayes":         GaussianNB(),
        "SVM":                 SVC(probability=True, random_state=SEED),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=SEED),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=100, random_state=SEED),
        "AdaBoost":            AdaBoostClassifier(n_estimators=100, random_state=SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = {}

    for name, model in base_models.items():
        cv_scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring="accuracy")
        model.fit(X_train_s, y_train)
        yp  = model.predict(X_test_s)
        ypr = model.predict_proba(X_test_s)[:, 1]
        results[name] = {
            "model":    model,
            "cv_mean":  cv_scores.mean(),
            "cv_std":   cv_scores.std(),
            "accuracy": accuracy_score(y_test, yp),
            "auc":      roc_auc_score(y_test, ypr),
            "f1":       f1_score(y_test, yp),
            "precision":precision_score(y_test, yp),
            "recall":   recall_score(y_test, yp),
            "y_pred":   yp,
            "y_prob":   ypr,
            "cm":       confusion_matrix(y_test, yp),
        }

    # Voting
    voting = VotingClassifier(estimators=[
        ("rf",  RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ("gb",  GradientBoostingClassifier(n_estimators=100, random_state=SEED)),
        ("svc", SVC(probability=True, random_state=SEED)),
        ("lr",  LogisticRegression(max_iter=1000, random_state=SEED)),
    ], voting="soft")
    voting.fit(X_train_s, y_train)
    yp_v  = voting.predict(X_test_s)
    ypr_v = voting.predict_proba(X_test_s)[:, 1]
    cv_v  = cross_val_score(voting, X_train_s, y_train, cv=cv, scoring="accuracy")
    results["Voting Ensemble"] = {
        "model": voting, "cv_mean": cv_v.mean(), "cv_std": cv_v.std(),
        "accuracy": accuracy_score(y_test, yp_v), "auc": roc_auc_score(y_test, ypr_v),
        "f1": f1_score(y_test, yp_v), "precision": precision_score(y_test, yp_v),
        "recall": recall_score(y_test, yp_v), "y_pred": yp_v, "y_prob": ypr_v,
        "cm": confusion_matrix(y_test, yp_v),
    }

    # Stacking
    stacking = StackingClassifier(estimators=[
        ("rf",  RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ("gb",  GradientBoostingClassifier(n_estimators=100, random_state=SEED)),
        ("svc", SVC(probability=True, random_state=SEED)),
        ("ada", AdaBoostClassifier(n_estimators=50, random_state=SEED)),
    ], final_estimator=LogisticRegression(max_iter=1000), cv=5)
    stacking.fit(X_train_s, y_train)
    yp_s  = stacking.predict(X_test_s)
    ypr_s = stacking.predict_proba(X_test_s)[:, 1]
    cv_s  = cross_val_score(stacking, X_train_s, y_train, cv=cv, scoring="accuracy")
    results["Stacking Ensemble"] = {
        "model": stacking, "cv_mean": cv_s.mean(), "cv_std": cv_s.std(),
        "accuracy": accuracy_score(y_test, yp_s), "auc": roc_auc_score(y_test, ypr_s),
        "f1": f1_score(y_test, yp_s), "precision": precision_score(y_test, yp_s),
        "recall": recall_score(y_test, yp_s), "y_pred": yp_s, "y_prob": ypr_s,
        "cm": confusion_matrix(y_test, yp_s),
    }

    # Feature importance from RF
    rf_model = results["Random Forest"]["model"]
    importances = pd.Series(rf_model.feature_importances_, index=data.feature_names).sort_values(ascending=False)

    return data, X, y, X_train, X_test, y_train, y_test, scaler, results, importances

# ── Load ───────────────────────────────────────────────────────────────────────
with st.spinner("Training models… (first load only)"):
    data, X, y, X_train, X_test, y_train, y_test, scaler, results, importances = load_and_train()

feature_names = list(data.feature_names)
ENSEMBLE_NAMES = ["Voting Ensemble", "Stacking Ensemble"]
BASE_NAMES     = [k for k in results if k not in ENSEMBLE_NAMES]
COLORS = {"Voting Ensemble": "#1e3a8a", "Stacking Ensemble": "#7c3aed",
          "Logistic Regression": "#0891b2", "Decision Tree": "#d97706",
          "Naive Bayes": "#059669", "SVM": "#dc2626",
          "Random Forest": "#2563eb", "Gradient Boosting": "#ea580c", "AdaBoost": "#9333ea"}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 Hybrid Ensemble\n### Breast Cancer Predictor")
    st.markdown("---")
    page = st.radio("Navigate", ["🏠 Overview", "📊 Model Comparison",
                                  "🔬 Predict", "📈 Visualizations", "🧪 Dataset Explorer"])
    st.markdown("---")
    st.markdown("**Dataset**\n\nBreast Cancer Wisconsin\n\n569 samples · 30 features · 2 classes")
    st.markdown("**Best AUC-ROC**\n\n✅ Voting: **99.50%**\n\n✅ Stacking: **99.44%**")

page = page.split(" ", 1)[1]  # strip emoji

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown("# 🧬 Hybrid Ensemble Learning Model")
    st.markdown("### High-Accuracy Breast Cancer Prediction System")
    st.markdown("---")

    # Top KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📦 Total Samples", "569")
    c2.metric("🔢 Features", "30")
    c3.metric("🏷️ Classes", "2")
    c4.metric("🗳️ Voting AUC-ROC", f"{results['Voting Ensemble']['auc']:.2%}")
    c5.metric("📚 Stacking AUC-ROC", f"{results['Stacking Ensemble']['auc']:.2%}")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="section-header">Project Architecture</div>', unsafe_allow_html=True)
        st.markdown("""
**Base Classifiers (7)**
- Logistic Regression, Decision Tree, Naive Bayes
- SVM, Random Forest, Gradient Boosting, AdaBoost

**Ensemble Strategy 1 — Soft Voting**
- Combines: RF + GB + SVM + LR
- Aggregates predicted probabilities, equal weights

**Ensemble Strategy 2 — Stacking**
- Level-0: RF + GB + SVM + AdaBoost (5-fold CV)
- Level-1 Meta-learner: Logistic Regression

**Evaluation**
- 5-Fold Stratified Cross-Validation
- Metrics: Accuracy · AUC-ROC · F1 · Precision · Recall
        """)

    with col2:
        st.markdown('<div class="section-header">Ensemble Results at a Glance</div>', unsafe_allow_html=True)
        metrics_df = pd.DataFrame({
            "Metric": ["Accuracy", "AUC-ROC", "F1-Score", "Precision", "Recall"],
            "Voting Ensemble": [
                f"{results['Voting Ensemble']['accuracy']:.2%}",
                f"{results['Voting Ensemble']['auc']:.2%}",
                f"{results['Voting Ensemble']['f1']:.2%}",
                f"{results['Voting Ensemble']['precision']:.2%}",
                f"{results['Voting Ensemble']['recall']:.2%}",
            ],
            "Stacking Ensemble": [
                f"{results['Stacking Ensemble']['accuracy']:.2%}",
                f"{results['Stacking Ensemble']['auc']:.2%}",
                f"{results['Stacking Ensemble']['f1']:.2%}",
                f"{results['Stacking Ensemble']['precision']:.2%}",
                f"{results['Stacking Ensemble']['recall']:.2%}",
            ],
        })
        st.dataframe(metrics_df.set_index("Metric"), use_container_width=True)

        # Class distribution donut
        counts = np.bincount(y)
        fig = go.Figure(go.Pie(
            labels=["Benign", "Malignant"], values=[counts[1], counts[0]],
            hole=0.55, marker_colors=["#22c55e", "#ef4444"],
            textinfo="label+percent"
        ))
        fig.update_layout(title="Class Distribution", height=280,
                          margin=dict(t=40, b=0, l=0, r=0),
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Comparison":
    st.markdown("# 📊 Model Comparison")
    st.markdown("---")

    # Full metrics table
    rows = []
    for name, r in results.items():
        rows.append({"Model": name, "CV Accuracy": f"{r['cv_mean']:.4f} ± {r['cv_std']:.4f}",
                     "Test Accuracy": r["accuracy"], "AUC-ROC": r["auc"],
                     "F1-Score": r["f1"], "Precision": r["precision"], "Recall": r["recall"]})
    df = pd.DataFrame(rows).set_index("Model")

    def highlight_ensemble(row):
        if row.name in ENSEMBLE_NAMES:
            return ["background-color: #dbeafe; font-weight: bold"] * len(row)
        return [""] * len(row)

    st.dataframe(
        df.style.highlight_max(subset=["Test Accuracy","AUC-ROC","F1-Score","Precision","Recall"],
                               color="#bbf7d0").apply(highlight_ensemble, axis=1).format({
            "Test Accuracy": "{:.2%}", "AUC-ROC": "{:.2%}",
            "F1-Score": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}"
        }),
        use_container_width=True, height=380
    )

    st.markdown("---")

    # Bar chart comparison
    metric_choice = st.selectbox("Select metric to visualise", ["accuracy","auc","f1","precision","recall"],
                                  format_func=lambda x: {"accuracy":"Accuracy","auc":"AUC-ROC",
                                  "f1":"F1-Score","precision":"Precision","recall":"Recall"}[x])
    model_list = list(results.keys())
    vals   = [results[m][metric_choice] for m in model_list]
    colors = [COLORS.get(m, "#64748b") for m in model_list]

    fig = go.Figure(go.Bar(
        x=model_list, y=vals,
        marker_color=colors,
        text=[f"{v:.2%}" for v in vals], textposition="outside",
    ))
    fig.update_layout(
        title=f"{metric_choice.upper()} — All Models",
        yaxis=dict(tickformat=".0%", range=[0.88, 1.02]),
        height=420, plot_bgcolor="white",
        margin=dict(t=50, b=60)
    )
    fig.update_xaxes(tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

    # CV vs Test scatter
    st.markdown("### Cross-Validation vs Test Accuracy")
    fig2 = go.Figure()
    for name in results:
        r = results[name]
        fig2.add_trace(go.Scatter(
            x=[r["cv_mean"]], y=[r["accuracy"]],
            mode="markers+text", name=name,
            text=[name], textposition="top center",
            marker=dict(size=14, color=COLORS.get(name,"#64748b"),
                        symbol="star" if name in ENSEMBLE_NAMES else "circle"),
            error_x=dict(type="data", array=[r["cv_std"]], visible=True)
        ))
    fig2.add_shape(type="line", x0=0.9, y0=0.9, x1=1.0, y1=1.0,
                   line=dict(dash="dash", color="gray", width=1))
    fig2.update_layout(height=420, plot_bgcolor="white", showlegend=False,
                       xaxis_title="CV Accuracy (train)", yaxis_title="Test Accuracy",
                       xaxis=dict(tickformat=".0%"), yaxis=dict(tickformat=".0%"))
    st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Predict":
    st.markdown("# 🔬 Patient Prediction")
    st.markdown("Input feature values below and select a model to generate a prediction.")
    st.markdown("---")

    pred_mode = st.radio("Input Mode", ["Manual Input", "Upload CSV"], horizontal=True)
    selected_model_name = st.selectbox("Prediction Model", list(results.keys()))

    if pred_mode == "Manual Input":
        st.markdown("### Feature Input")
        st.info("💡 Default values are the dataset feature means. Adjust sliders to match patient data.")

        feature_means = X.mean()
        feature_mins  = X.min()
        feature_maxs  = X.max()

        input_vals = {}
        cols = st.columns(3)
        for i, feat in enumerate(feature_names):
            with cols[i % 3]:
                input_vals[feat] = st.slider(
                    feat, float(feature_mins[feat]), float(feature_maxs[feat]),
                    float(feature_means[feat]), format="%.4f", key=f"slider_{feat}"
                )

        if st.button("🧬 Run Prediction", type="primary", use_container_width=True):
            input_arr = np.array([[input_vals[f] for f in feature_names]])
            input_scaled = scaler.transform(input_arr)
            model = results[selected_model_name]["model"]
            pred  = model.predict(input_scaled)[0]
            prob  = model.predict_proba(input_scaled)[0]

            st.markdown("---")
            c1, c2 = st.columns(2)
            with c1:
                if pred == 0:
                    st.markdown('<div class="prediction-malignant">'
                                '<h2>⚠️ MALIGNANT</h2>'
                                f'<h3>Confidence: {prob[0]:.1%}</h3>'
                                '<p>High-risk prediction. Clinical review recommended.</p>'
                                '</div>', unsafe_allow_html=True)
                else:
                    st.markdown('<div class="prediction-benign">'
                                '<h2>✅ BENIGN</h2>'
                                f'<h3>Confidence: {prob[1]:.1%}</h3>'
                                '<p>Low-risk prediction. Routine follow-up advised.</p>'
                                '</div>', unsafe_allow_html=True)
            with c2:
                fig = go.Figure(go.Bar(
                    x=["Malignant", "Benign"], y=[prob[0], prob[1]],
                    marker_color=["#ef4444", "#22c55e"],
                    text=[f"{prob[0]:.1%}", f"{prob[1]:.1%}"],
                    textposition="outside"
                ))
                fig.update_layout(title="Class Probabilities", yaxis_range=[0, 1.1],
                                  height=300, plot_bgcolor="white",
                                  yaxis_tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)

    else:  # Upload CSV
        st.markdown("### Upload CSV")
        st.info(f"CSV must have these 30 columns: {', '.join(feature_names[:5])}... (same order as dataset)")
        uploaded = st.file_uploader("Upload patient CSV", type=["csv"])
        if uploaded:
            df_up = pd.read_csv(uploaded)
            st.dataframe(df_up.head(), use_container_width=True)
            if all(f in df_up.columns for f in feature_names):
                X_up = df_up[feature_names].values
                X_up_s = scaler.transform(X_up)
                model = results[selected_model_name]["model"]
                preds = model.predict(X_up_s)
                probs = model.predict_proba(X_up_s)
                df_up["Prediction"] = ["Malignant" if p == 0 else "Benign" for p in preds]
                df_up["Malignant Prob"] = probs[:, 0].round(4)
                df_up["Benign Prob"]    = probs[:, 1].round(4)
                st.success(f"✅ Predictions complete — {len(df_up)} samples")
                st.dataframe(df_up[["Prediction", "Malignant Prob", "Benign Prob"]].head(20),
                             use_container_width=True)
                csv_out = df_up.to_csv(index=False).encode()
                st.download_button("⬇️ Download Results CSV", csv_out, "predictions.csv", "text/csv")
            else:
                st.error("CSV missing required feature columns.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Visualizations":
    st.markdown("# 📈 Visualizations")
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["ROC Curves", "Confusion Matrices", "Feature Importance", "Radar Chart"])

    # ── ROC Curves ──
    with tab1:
        st.markdown("### ROC Curves — All Models")
        show_models = st.multiselect("Select models", list(results.keys()), default=list(results.keys()))
        fig = go.Figure()
        fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray"))
        for name in show_models:
            r = results[name]
            fpr, tpr, _ = roc_curve(y_test, r["y_prob"])
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines", name=f"{name} (AUC={r['auc']:.3f})",
                line=dict(color=COLORS.get(name,"#64748b"),
                          width=3 if name in ENSEMBLE_NAMES else 1.5)
            ))
        fig.update_layout(
            xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
            height=520, plot_bgcolor="white",
            legend=dict(x=0.55, y=0.08, bgcolor="rgba(255,255,255,0.9)", bordercolor="#e2e8f0")
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Confusion Matrices ──
    with tab2:
        st.markdown("### Confusion Matrices")
        cm_models = st.multiselect("Select models", list(results.keys()),
                                    default=["Voting Ensemble", "Stacking Ensemble", "Random Forest"])
        if cm_models:
            cols = st.columns(min(len(cm_models), 3))
            for i, name in enumerate(cm_models):
                with cols[i % 3]:
                    cm = results[name]["cm"]
                    fig = px.imshow(
                        cm, text_auto=True,
                        labels=dict(x="Predicted", y="Actual", color="Count"),
                        x=["Malignant", "Benign"], y=["Malignant", "Benign"],
                        color_continuous_scale=[[0,"#dbeafe"],[1,"#1e3a8a"]],
                        title=name
                    )
                    fig.update_layout(height=280, margin=dict(t=50,b=20,l=20,r=20),
                                      coloraxis_showscale=False)
                    st.plotly_chart(fig, use_container_width=True)
                    acc = results[name]["accuracy"]
                    rec = results[name]["recall"]
                    st.caption(f"Acc: {acc:.2%} · Recall: {rec:.2%}")

    # ── Feature Importance ──
    with tab3:
        st.markdown("### Feature Importance (Random Forest)")
        top_n = st.slider("Top N features", 5, 30, 15)
        top_imp = importances.head(top_n)
        colors_feat = ["#1e3a8a" if i < 3 else "#2563eb" if i < 6 else "#60a5fa"
                       for i in range(top_n)]
        fig = go.Figure(go.Bar(
            x=top_imp.values[::-1], y=top_imp.index[::-1],
            orientation="h", marker_color=colors_feat[::-1],
            text=[f"{v:.4f}" for v in top_imp.values[::-1]], textposition="outside"
        ))
        fig.update_layout(
            title=f"Top {top_n} Feature Importances",
            xaxis_title="Importance Score", height=max(400, top_n * 28),
            plot_bgcolor="white", margin=dict(l=200, t=50)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Importance by category
        cats = {"Size (worst)":["worst radius","worst perimeter","worst area"],
                "Shape (worst)":["worst concavity","worst concave points","worst compactness"],
                "Size (mean)":["mean radius","mean perimeter","mean area"],
                "Shape (mean)":["mean concavity","mean concave points","mean compactness"],
                "Texture":["mean texture","worst texture"],
                "Other":["mean smoothness","mean symmetry","mean fractal dimension",
                         "worst smoothness","worst symmetry","worst fractal dimension",
                         "radius error","texture error","perimeter error","area error",
                         "smoothness error","compactness error","concavity error",
                         "concave points error","symmetry error","fractal dimension error"]}
        cat_sums = {cat: sum(importances.get(f, 0) for f in feats) for cat, feats in cats.items()}
        fig2 = go.Figure(go.Pie(
            labels=list(cat_sums.keys()), values=list(cat_sums.values()),
            hole=0.4, marker_colors=["#1e3a8a","#2563eb","#60a5fa","#93c5fd","#bfdbfe","#dbeafe"]
        ))
        fig2.update_layout(title="Importance by Feature Category", height=380)
        st.plotly_chart(fig2, use_container_width=True)

    # ── Radar Chart ──
    with tab4:
        st.markdown("### Model Performance Radar Chart")
        radar_models = st.multiselect("Select models", list(results.keys()),
                                       default=["Voting Ensemble", "Stacking Ensemble",
                                                "Logistic Regression", "Random Forest"])
        if radar_models:
            metrics_r = ["accuracy", "auc", "f1", "precision", "recall"]
            labels_r  = ["Accuracy", "AUC-ROC", "F1-Score", "Precision", "Recall"]
            fig = go.Figure()
            for name in radar_models:
                vals_r = [results[name][m] for m in metrics_r]
                fig.add_trace(go.Scatterpolar(
                    r=vals_r + [vals_r[0]], theta=labels_r + [labels_r[0]],
                    fill="toself", name=name,
                    line=dict(color=COLORS.get(name,"#64748b"),
                              width=3 if name in ENSEMBLE_NAMES else 1.5),
                    opacity=0.7
                ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0.88, 1.0],
                                           tickformat=".0%")),
                height=500, showlegend=True
            )
            st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — DATASET EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Dataset Explorer":
    st.markdown("# 🧪 Dataset Explorer")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Raw Data", "Feature Distributions", "Correlation Heatmap"])

    with tab1:
        df_show = X.copy()
        df_show["Target"] = y.map({0: "Malignant", 1: "Benign"})
        st.markdown(f"**{len(df_show)} samples · {X.shape[1]} features**")
        search = st.text_input("Filter by class", "")
        if search:
            df_show = df_show[df_show["Target"].str.contains(search, case=False)]
        st.dataframe(df_show, use_container_width=True, height=400)

    with tab2:
        feat_sel = st.selectbox("Select feature", feature_names)
        df_plot = X[[feat_sel]].copy()
        df_plot["Class"] = y.map({0: "Malignant", 1: "Benign"})
        fig = px.histogram(df_plot, x=feat_sel, color="Class",
                           color_discrete_map={"Malignant":"#ef4444","Benign":"#22c55e"},
                           nbins=40, barmode="overlay", opacity=0.7,
                           title=f"Distribution of {feat_sel} by Class")
        fig.update_layout(height=420, plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Benign Mean",    f"{X[feat_sel][y==1].mean():.4f}")
            st.metric("Benign Std",     f"{X[feat_sel][y==1].std():.4f}")
        with c2:
            st.metric("Malignant Mean", f"{X[feat_sel][y==0].mean():.4f}")
            st.metric("Malignant Std",  f"{X[feat_sel][y==0].std():.4f}")

    with tab3:
        top_k = st.slider("Show top-k correlated features", 5, 20, 12)
        top_feats = importances.head(top_k).index.tolist()
        corr = X[top_feats].corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title=f"Correlation Matrix — Top {top_k} Features")
        fig.update_layout(height=550)
        st.plotly_chart(fig, use_container_width=True)
