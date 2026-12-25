import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from try_ai import show_try_ai
from game import show_game


# Page configuration
st.set_page_config(
    page_title="DigitSense AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load CSS
with open("style.css", encoding="utf-8") as file:
    st.markdown(
        f"<style>{file.read()}</style>",
        unsafe_allow_html=True
    )


# Load actual project results
metrics = pd.read_csv(
    "results/test_metrics.csv"
).iloc[0]

experiments = pd.read_csv(
    "results/experiment_results.csv"
)

history = pd.read_csv(
    "results/best_history.csv"
)

best = experiments.sort_values(
    ["Validation Accuracy", "Validation Loss"],
    ascending=[False, True]
).iloc[0]


# Sidebar
with st.sidebar:

    st.html("""
        <div class="logo">
            DigitSense <span>AI</span>
        </div>

        <div class="logo-sub">
            HANDWRITING RECOGNITION
        </div>
    """)

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "✏️ Try AI",
            "🎮 Human vs AI",
            "📊 Model Analytics",
            "🧪 Experiments"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.html("""
        <div class="status-box">
            ● Training Complete
        </div>
    """)

    st.write("")

    st.caption("MODEL INFORMATION")

    st.write("Framework · PyTorch")
    st.write("Tracking · MLflow")
    st.write("Architecture · ANN")
    st.write("Classes · 10")

    st.divider()

    st.caption("Developed by")
    st.markdown("**The Syntax Squad**")

    st.caption("UET Lahore · BS Artificial Intelligence")


# Reusable statistics card
def stat_card(label, value, detail):

    st.html(f"""
        <div class="stat-card">
            <div class="stat-label">
                {label}
            </div>

            <div class="stat-value">
                {value}
            </div>

            <div class="stat-detail">
                {detail}
            </div>
        </div>
    """)


# Reusable feature card
def feature_card(icon, title, description):

    st.html(f"""
        <div class="feature-card">

            <div class="feature-icon">
                {icon}
            </div>

            <div class="feature-title">
                {title}
            </div>

            <div class="feature-description">
                {description}
            </div>

        </div>
    """)


# Section heading
def section_title(title):

    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )


# HOME PAGE
if page == "🏠 Home":

    st.html("""
        <div class="hero">

            <div class="badge">
                PYTORCH · DEEP LEARNING
            </div>

            <h1>
                Your handwriting.<br>
                <span class="gradient-text">
                    Recognized by AI.
                </span>
            </h1>

            <p>
                Explore handwritten digit recognition
                with an artificial neural network.
                Discover how 64 pixels become a
                prediction, explore model performance
                and challenge the AI.
            </p>

        </div>
    """)

    # Statistics
    col1, col2, col3, col4 = st.columns(4)

    with col1:

        stat_card(
            "Test Accuracy",
            f"{metrics['Accuracy']:.2f}%",
            "270 unseen test images"
        )

    with col2:

        stat_card(
            "Dataset Size",
            "1,797",
            "Handwritten digit images"
        )

    with col3:

        stat_card(
            "Digit Classes",
            "10",
            "Digits from 0 to 9"
        )

    with col4:

        stat_card(
            "Experiments",
            str(len(experiments)),
            "Completed training runs"
        )

    # Features
    section_title("Explore DigitSense")

    col1, col2, col3 = st.columns(3)

    with col1:

        feature_card(
            "✏️",
            "Draw & Predict",
            "Draw a handwritten digit and discover "
            "what the neural network predicts."
        )

    with col2:

        feature_card(
            "🎮",
            "Human vs AI",
            "Challenge the neural network in a "
            "digit recognition game."
        )

    with col3:

        feature_card(
            "📊",
            "Model Insights",
            "Explore performance metrics, training "
            "curves and experiment comparisons."
        )

    # Interactive learning graph
    section_title("Model Learning Progress")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history["epoch"],
            y=history["train_accuracy"],
            mode="lines",
            name="Training Accuracy",
            line=dict(
                color="#A78BFA",
                width=3
            )
        )
    )

    fig.add_trace(
        go.Scatter(
            x=history["epoch"],
            y=history["val_accuracy"],
            mode="lines",
            name="Validation Accuracy",
            line=dict(
                color="#2DD4BF",
                width=3
            )
        )
    )

    fig.update_layout(
        height=390,
        paper_bgcolor="#111A2C",
        plot_bgcolor="#111A2C",

        font=dict(
            color="#CBD5E1",
            size=13
        ),

        xaxis=dict(
            title="Epoch",
            gridcolor="#26334A"
        ),

        yaxis=dict(
            title="Accuracy (%)",
            gridcolor="#26334A"
        ),

        legend=dict(
            orientation="h",
            y=1.15
        ),

        hovermode="x unified",

        margin=dict(
            l=40,
            r=30,
            t=65,
            b=50
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


# TRY AI PAGE
elif page == "✏️ Try AI":

    show_try_ai()


# GAME PAGE
elif page == "🎮 Human vs AI":

    show_game()


# MODEL ANALYTICS
elif page == "📊 Model Analytics":

    section_title("Model Analytics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        stat_card(
            "Accuracy",
            f"{metrics['Accuracy']:.2f}%",
            "Test dataset"
        )

    with col2:
        stat_card(
            "Precision",
            f"{metrics['Precision']:.2f}%",
            "Weighted average"
        )

    with col3:
        stat_card(
            "Recall",
            f"{metrics['Recall']:.2f}%",
            "Weighted average"
        )

    with col4:
        stat_card(
            "F1 Score",
            f"{metrics['F1 Score']:.2f}%",
            "Weighted average"
        )

    section_title("Classification Performance")

    col1, col2 = st.columns(2)

    with col1:
        st.image("results/confusion_matrix.png")

    with col2:
        st.image("results/digit_accuracy.png")

    section_title("Training and Validation")

    st.image(
        f"results/run_{int(best['Run'])}.png"
    )

    section_title("Sample Predictions")

    st.image("results/sample_predictions.png")


# EXPERIMENTS PAGE
elif page == "🧪 Experiments":

    section_title("Experiment Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:

        stat_card(
            "Best Experiment",
            f"Run {int(best['Run'])}",
            "Highest validation accuracy"
        )

    with col2:

        stat_card(
            "Learning Rate",
            str(best["Learning Rate"]),
            "Adam optimizer"
        )

    with col3:

        stat_card(
            "Hidden Neurons",
            str(int(best["Hidden Size"])),
            "Selected architecture"
        )

    section_title("Experiment Comparison")

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=[
                f"Run {i}"
                for i in experiments["Run"]
            ],

            y=experiments["Validation Accuracy"],

            text=[
                f"{v:.2f}%"
                for v in experiments["Validation Accuracy"]
            ],

            textposition="outside",

            marker_color=[
                "#2DD4BF" if run == best["Run"]
                else "#8B5CF6"
                for run in experiments["Run"]
            ]
        )
    )

    fig.update_layout(
        height=420,
        paper_bgcolor="#111A2C",
        plot_bgcolor="#111A2C",
        font=dict(color="#E2E8F0"),
        yaxis=dict(
            title="Validation Accuracy (%)",
            range=[90, 100],
            gridcolor="#26334A"
        ),
        xaxis=dict(
            title="Experiment"
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    section_title("Experiment Details")

    st.dataframe(
        experiments.iloc[:, :7].round(4),
        width="stretch",
        hide_index=True
    )

    selected_run = st.selectbox(
        "Select an experiment to view its training curves",
        experiments["Run"].tolist()
    )

    st.image(
        f"results/run_{selected_run}.png"
    )

    st.download_button(
        "Download Experiment Results",
        data=experiments.to_csv(index=False),
        file_name="experiment_results.csv",
        mime="text/csv"
    )


# Footer
st.html("""
    <div class="footer">
        DigitSense AI · The Syntax Squad<br>
        Programming for Artificial Intelligence · UET Lahore
    </div>
""")