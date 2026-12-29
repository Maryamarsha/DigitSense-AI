import streamlit as st
import pandas as pd
import plotly.graph_objects as go


# Page configuration
st.set_page_config(
    page_title="DigitSense AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


from try_ai import show_try_ai
from game import show_game


# Load CSS
with open("style.css", encoding="utf-8") as file:

    st.html(
        f"<style>{file.read()}</style>"
    )


# Additional styling
st.html("""
<style>

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4 {
    color: #F8FAFC;
}

[data-testid="stWidgetLabel"] p {
    color: #CBD5E1;
}

[data-testid="stCaptionContainer"] p {
    color: #94A3B8;
}

</style>
""")


# Load actual MNIST results
metrics = pd.read_csv(
    "mnist_results/test_metrics.csv"
).iloc[0]

experiments = pd.read_csv(
    "mnist_results/experiment_results.csv"
)

history = pd.read_csv(
    "mnist_results/best_history.csv"
)

predictions = pd.read_csv(
    "mnist_results/predictions.csv"
)


# Select best experiment
best = experiments.sort_values(
    ["Validation Accuracy", "Validation Loss"],
    ascending=[False, True]
).iloc[0]


correct = (
    predictions["Actual"]
    == predictions["Predicted"]
).sum()

incorrect = len(predictions) - correct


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
            ● MNIST Training Complete
        </div>
    """)

    st.write("")

    st.caption("MODEL INFORMATION")

    st.write("Framework · PyTorch")

    st.write("Tracking · MLflow")

    st.write("Dataset · MNIST")

    st.write("Architecture · ANN")

    st.write("Input · 784 Features")

    st.write(
        f"Hidden Neurons · "
        f"{int(best['Hidden Size'])}"
    )

    st.write("Classes · 10")

    st.divider()

    st.caption("Developed by")

    st.markdown("**The Syntax Squad**")

    st.caption(
        "UET Lahore · BS Artificial Intelligence"
    )


# Statistics card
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


# Feature card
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


def section_title(title):

    st.html(
        f'<div class="section-title">{title}</div>'
    )


# HOME PAGE
if page == "🏠 Home":

    st.html("""
        <div class="hero">

            <div class="badge">
                PYTORCH · MNIST · DEEP LEARNING
            </div>

            <h1>

                Your handwriting.<br>

                <span class="gradient-text">
                    Recognized by AI.
                </span>

            </h1>

            <p>
                Discover the power of handwritten
                digit recognition. Draw numbers,
                hear their pronunciation, explore
                neural network predictions and
                challenge artificial intelligence.
            </p>

        </div>
    """)

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        stat_card(
            "Test Accuracy",
            f"{metrics['Accuracy']:.2f}%",
            "10,000 unseen test images"
        )

    with col2:

        stat_card(
            "Dataset Size",
            "70,000",
            "MNIST handwritten images"
        )

    with col3:

        stat_card(
            "Input Features",
            "784",
            "28 × 28 image resolution"
        )

    with col4:

        stat_card(
            "Experiments",
            len(experiments),
            "30 epochs per experiment"
        )


    section_title("Explore DigitSense")

    col1, col2, col3 = st.columns(3)

    with col1:

        feature_card(
            "✏️",
            "Draw & Predict",
            "Draw any single digit and receive "
            "a prediction, spelling and "
            "voice pronunciation."
        )

    with col2:

        feature_card(
            "🎮",
            "Human vs AI",
            "Challenge our neural network "
            "in a five-round handwritten "
            "digit recognition game."
        )

    with col3:

        feature_card(
            "📊",
            "Model Insights",
            "Explore accuracy, classification "
            "results and six MLflow experiments."
        )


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

        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


    section_title("Dataset Distribution")

    col1, col2, col3 = st.columns(3)

    with col1:

        stat_card(
            "Training Images",
            "54,000",
            "Used for learning"
        )

    with col2:

        stat_card(
            "Validation Images",
            "6,000",
            "Used for model selection"
        )

    with col3:

        stat_card(
            "Testing Images",
            "10,000",
            "Used for final evaluation"
        )

    st.caption(
        "Reported accuracy is measured on the "
        "MNIST test dataset. Recognition of "
        "mouse drawings may vary."
    )


# TRY AI PAGE
elif page == "✏️ Try AI":

    show_try_ai()


# GAME PAGE
elif page == "🎮 Human vs AI":

    show_game()


# ANALYTICS PAGE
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


    section_title("Prediction Summary")

    col1, col2, col3 = st.columns(3)

    with col1:

        stat_card(
            "Total Predictions",
            f"{len(predictions):,}",
            "MNIST test images"
        )

    with col2:

        stat_card(
            "Correct Predictions",
            f"{correct:,}",
            "Successfully classified"
        )

    with col3:

        stat_card(
            "Incorrect Predictions",
            f"{incorrect:,}",
            "Misclassified images"
        )


    section_title("Classification Performance")

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            "mnist_results/confusion_matrix.png"
        )

    with col2:

        st.image(
            "mnist_results/digit_accuracy.png"
        )


    section_title("Training and Validation")

    st.image(
        f"mnist_results/run_{int(best['Run'])}.png"
    )


    section_title("Sample Predictions")

    st.image(
        "mnist_results/sample_predictions.png"
    )


    section_title("Where the Model Makes Mistakes")

    st.image(
        "mnist_results/incorrect_predictions.png"
    )


    section_title("Classification Report")

    report = pd.read_csv(
        "mnist_results/classification_report.csv",
        index_col=0
    )

    st.dataframe(
        report.round(4),
        width="stretch"
    )

    st.download_button(

        "Download Classification Report",

        data=report.to_csv(),

        file_name="classification_report.csv",

        mime="text/csv"
    )


# EXPERIMENTS PAGE
elif page == "🧪 Experiments":

    section_title("Experiment Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        stat_card(
            "Best Experiment",
            f"Run {int(best['Run'])}",
            "Selected model"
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

    with col4:

        stat_card(
            "Best Epoch",
            str(int(best["Best Epoch"])),
            "Best checkpoint"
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
                f"{value:.2f}%"
                for value in experiments[
                    "Validation Accuracy"
                ]
            ],

            textposition="outside",

            marker_color=[

                "#2DD4BF"
                if run == best["Run"]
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

            title="Best Validation Accuracy (%)",

            range=[
                experiments[
                    "Validation Accuracy"
                ].min() - 0.8,
                100
            ],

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

    display_results = experiments.drop(

        columns=["Run ID", "Model URI"],

        errors="ignore"
    )

    st.dataframe(
        display_results.round(4),
        width="stretch",
        hide_index=True
    )


    section_title("Explore Training Curves")

    run_numbers = experiments["Run"].tolist()

    selected_run = st.selectbox(

        "Select Experiment",

        run_numbers,

        index=run_numbers.index(
            int(best["Run"])
        )
    )

    st.image(
        f"mnist_results/run_{selected_run}.png"
    )

    st.download_button(

        "Download Experiment Results",

        data=display_results.to_csv(index=False),

        file_name="mnist_experiment_results.csv",

        mime="text/csv"
    )


# Footer
st.html("""
    <div class="footer">

        DigitSense AI · The Syntax Squad<br>

        Programming for Artificial Intelligence
        · UET Lahore

    </div>
""")
