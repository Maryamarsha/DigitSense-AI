import streamlit as st
import torch
import random
import numpy as np

from PIL import Image
from data_loader import get_data_loaders
from try_ai import load_model


# Load test images
@st.cache_data
def get_game_data():

    _, _, test_loader = get_data_loaders()

    images, labels = test_loader.dataset.tensors

    return images.numpy(), labels.numpy()


# Start a new game
def start_game(total_images):

    st.session_state.game_indices = random.sample(
        range(total_images), 5
    )

    st.session_state.round_number = 0
    st.session_state.human_score = 0
    st.session_state.ai_score = 0
    st.session_state.answered = False
    st.session_state.human_guess = None
    st.session_state.ai_guess = None
    st.session_state.ai_confidence = 0


# Score card
def score_card(title, score, color):

    st.html(f"""
        <div style="
            background:#111A2C;
            border:1px solid {color};
            border-radius:20px;
            padding:24px;
            text-align:center;
        ">

            <div style="
                color:#CBD5E1;
                font-size:17px;
                font-weight:600;
            ">
                {title}
            </div>

            <div style="
                font-size:50px;
                font-weight:800;
                color:{color};
            ">
                {score}
            </div>

            <div style="
                color:#94A3B8;
                font-size:13px;
            ">
                POINTS
            </div>

        </div>
    """)


def show_game():

    model = load_model()

    images, labels = get_game_data()

    if "game_indices" not in st.session_state:

        start_game(len(images))

    st.html("""
        <div class="hero">

            <div class="badge">
                INTERACTIVE CHALLENGE
            </div>

            <h1>
                Human
                <span class="gradient-text">
                    vs AI
                </span>
            </h1>

            <p>
                Five handwritten digits. Five rounds.
                Can you recognize more digits
                than our neural network?
            </p>

        </div>
    """)

    # Scoreboard
    col1, col2, col3 = st.columns([2, 1, 2])

    with col1:

        score_card(
            "👤 You",
            st.session_state.human_score,
            "#A78BFA"
        )

    with col2:

        st.html("""
            <div style="
                text-align:center;
                font-size:32px;
                font-weight:800;
                color:#64748B;
                padding-top:55px;
            ">
                VS
            </div>
        """)

    with col3:

        score_card(
            "🤖 DigitSense AI",
            st.session_state.ai_score,
            "#2DD4BF"
        )

    st.write("")

    # Final result
    if st.session_state.round_number >= 5:

        human = st.session_state.human_score
        ai = st.session_state.ai_score

        if human > ai:

            message = "🏆 You Win!"
            color = "#34D399"
            st.balloons()

        elif ai > human:

            message = "🤖 AI Wins!"
            color = "#A78BFA"

        else:

            message = "🤝 It's a Draw!"
            color = "#FBBF24"

        st.html(f"""
            <div style="
                text-align:center;
                padding:40px;
                background:#141D33;
                border-radius:22px;
                border:1px solid #354669;
                margin:25px 0;
            ">

                <div style="
                    color:#94A3B8;
                    letter-spacing:3px;
                    font-size:14px;
                ">
                    GAME COMPLETED
                </div>

                <h1 style="color:{color};">
                    {message}
                </h1>

                <p style="
                    color:#CBD5E1;
                    font-size:21px;
                ">
                    You: {human}/5
                    &nbsp; | &nbsp;
                    AI: {ai}/5
                </p>

            </div>
        """)

        if st.button(
            "🔄 Play Again",
            key="play_again"
        ):

            start_game(len(images))
            st.rerun()

        return

    # Current round
    current_round = st.session_state.round_number

    st.html(f"""
        <div class="section-title">
            Round {current_round + 1} of 5
        </div>
    """)

    completed = current_round + int(
        st.session_state.answered
    )

    st.progress(completed / 5)

    index = st.session_state.game_indices[current_round]

    image = images[index]
    actual_label = int(labels[index])

    # Display image
    left, right = st.columns([1, 1.5])

    with left:

        display_image = Image.fromarray(
            (image.reshape(8, 8) * 255).astype(
                np.uint8
            )
        )

        display_image = display_image.resize(
            (260, 260),
            Image.Resampling.NEAREST
        )

        st.image(display_image, width=260)

    with right:

        st.html("""
            <div class="section-title">
                Which digit do you see?
            </div>
        """)

        st.caption(
            "Choose your answer before the AI "
            "prediction is revealed."
        )

        # Digit buttons
        for row in range(2):

            columns = st.columns(5)

            for col in range(5):

                digit = row * 5 + col

                with columns[col]:

                    if st.button(
                        str(digit),
                        key=f"guess_{current_round}_{digit}",
                        disabled=st.session_state.answered,
                        width="stretch"
                    ):

                        st.session_state.human_guess = digit

                        # AI prediction
                        tensor = torch.tensor(
                            image,
                            dtype=torch.float32
                        ).reshape(1, 64)

                        with torch.no_grad():

                            outputs = model(tensor)

                            probabilities = torch.softmax(
                                outputs, dim=1
                            )

                            confidence, prediction = (
                                probabilities.max(dim=1)
                            )

                        ai_guess = prediction.item()

                        st.session_state.ai_guess = ai_guess

                        st.session_state.ai_confidence = (
                            confidence.item() * 100
                        )

                        # Update scores
                        if digit == actual_label:

                            st.session_state.human_score += 1

                        if ai_guess == actual_label:

                            st.session_state.ai_score += 1

                        st.session_state.answered = True

                        st.rerun()

        # Reveal answers
        if st.session_state.answered:

            human_guess = st.session_state.human_guess
            ai_guess = st.session_state.ai_guess
            confidence = st.session_state.ai_confidence

            if human_guess == actual_label:

                st.success(
                    f"✅ Your answer: {human_guess} — Correct!"
                )

            else:

                st.error(
                    f"❌ Your answer: {human_guess} — Incorrect"
                )

            if ai_guess == actual_label:

                st.success(
                    f"🤖 AI answer: {ai_guess} — Correct!"
                )

            else:

                st.error(
                    f"🤖 AI answer: {ai_guess} — Incorrect"
                )

            st.info(
                f"Actual digit: {actual_label} | "
                f"AI confidence: {confidence:.2f}%"
            )

            button_text = (
                "See Final Result 🏆"
                if current_round == 4
                else "Next Round →"
            )

            if st.button(
                button_text,
                key="next_round"
            ):

                st.session_state.round_number += 1
                st.session_state.answered = False
                st.session_state.human_guess = None
                st.session_state.ai_guess = None

                st.rerun()

    st.divider()

    if st.button("Restart Game", key="restart_game"):

        start_game(len(images))
        st.rerun()