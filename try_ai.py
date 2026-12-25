import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
import base64
import io
import hashlib

from PIL import Image
from model import DigitClassifier


# Digit names
DIGIT_NAMES = [
    "ZERO", "ONE", "TWO", "THREE",
    "FOUR", "FIVE", "SIX", "SEVEN",
    "EIGHT", "NINE"
]


# Load trained model
@st.cache_resource
def load_model():

    checkpoint = torch.load(
        "models/best_model.pth",
        map_location="cpu",
        weights_only=True
    )

    model = DigitClassifier(
        hidden_size=checkpoint["hidden_size"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


# Interactive drawing canvas
drawing_canvas = st.components.v2.component(
    "digitsense_canvas",

    html="""
    <div class="drawing-area">

        <canvas id="board"
            width="320"
            height="320">
        </canvas>

        <div class="buttons">

            <button id="predict">
                Predict Digit
            </button>

            <button id="undo">
                Undo
            </button>

            <button id="clear">
                Clear
            </button>

        </div>

        <div id="hint"></div>

    </div>
    """,

    css="""

    .drawing-area {
        width: 100%;
        text-align: center;
        padding: 12px 0;
        font-family: Arial, sans-serif;
    }

    canvas {
        display: block;
        background: black;
        outline: 2px solid #8B5CF6;
        border-radius: 20px;
        width: min(350px, 95%);
        height: auto;
        margin: auto;
        cursor: crosshair;
        touch-action: none;
        box-shadow: 0 0 30px #8B5CF630;
    }

    .buttons {
        display: flex;
        justify-content: center;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 22px;
    }

    button {
        padding: 14px 20px;
        border: none;
        border-radius: 12px;
        font-size: 14px;
        font-weight: 600;
        cursor: pointer;
        color: white;
        transition: 0.2s;
    }

    #predict {
        background: linear-gradient(
            90deg, #7C3AED, #4F46E5
        );
    }

    #undo {
        background: #334155;
    }

    #clear {
        background: #4C263B;
        color: #FDA4AF;
    }

    button:hover {
        transform: translateY(-2px);
        opacity: 0.9;
    }

    #hint {
        color: #94A3B8;
        font-size: 12px;
        margin-top: 12px;
        min-height: 20px;
    }

    """,

    js="""

    export default function(component) {

        const {
            parentElement,
            setStateValue
        } = component;

        const canvas =
            parentElement.querySelector("#board");

        const ctx = canvas.getContext("2d");

        const strokes = canvas.strokes ??= [];

        let drawing = false;
        let activePointer = null;

        function drawCanvas(context, showGuide) {

            context.fillStyle = "black";

            context.fillRect(0, 0, 320, 320);

            if (showGuide) {

                context.strokeStyle = "#393452";
                context.lineWidth = 1;

                context.setLineDash([5, 6]);

                context.strokeRect(
                    38, 20, 244, 280
                );

                context.setLineDash([]);
            }

            context.strokeStyle = "white";

            context.lineWidth = 26;

            context.lineCap = "round";

            context.lineJoin = "round";

            for (const stroke of strokes) {

                context.beginPath();

                context.moveTo(
                    stroke[0][0],
                    stroke[0][1]
                );

                for (const point of stroke) {

                    context.lineTo(
                        point[0],
                        point[1]
                    );
                }

                context.stroke();
            }
        }

        function getPosition(event) {

            const rect =
                canvas.getBoundingClientRect();

            return [

                (event.clientX - rect.left)
                * canvas.width / rect.width,

                (event.clientY - rect.top)
                * canvas.height / rect.height

            ];
        }

        canvas.onpointerdown = function(event) {

            if (activePointer !== null) return;

            drawing = true;

            activePointer = event.pointerId;

            canvas.setPointerCapture(
                event.pointerId
            );

            strokes.push([
                getPosition(event)
            ]);

            parentElement.querySelector(
                "#hint"
            ).textContent =
                "Press Predict Digit to update.";
        };

        canvas.onpointermove = function(event) {

            if (
                !drawing ||
                event.pointerId !== activePointer
            ) return;

            strokes[strokes.length - 1].push(
                getPosition(event)
            );

            drawCanvas(ctx, true);
        };

        function stopDrawing(event) {

            if (
                event.pointerId === activePointer
            ) {

                drawing = false;
                activePointer = null;

            }
        }

        canvas.onpointerup = stopDrawing;

        canvas.onpointercancel = stopDrawing;

        canvas.onlostpointercapture = stopDrawing;


        // Clear canvas
        parentElement.querySelector(
            "#clear"
        ).onclick = function() {

            strokes.length = 0;

            drawing = false;
            activePointer = null;

            drawCanvas(ctx, true);

            setStateValue("image", "");

            parentElement.querySelector(
                "#hint"
            ).textContent = "";
        };


        // Undo last stroke
        parentElement.querySelector(
            "#undo"
        ).onclick = function() {

            strokes.pop();

            drawing = false;
            activePointer = null;

            drawCanvas(ctx, true);

            setStateValue("image", "");

            parentElement.querySelector(
                "#hint"
            ).textContent =
                "Last stroke removed.";
        };


        // Predict digit
        parentElement.querySelector(
            "#predict"
        ).onclick = function() {

            const cleanCanvas =
                document.createElement("canvas");

            cleanCanvas.width = 320;
            cleanCanvas.height = 320;

            const cleanContext =
                cleanCanvas.getContext("2d");

            drawCanvas(cleanContext, false);

            const image =
                cleanCanvas.toDataURL("image/png");

            setStateValue("image", image);

            parentElement.querySelector(
                "#hint"
            ).textContent =
                "Drawing submitted for prediction.";
        };

        drawCanvas(ctx, true);
    }

    """
)


# Voice pronunciation
speak_digit = st.components.v2.component(
    "digitsense_voice",

    html="""
    <button id="speak">
        🔊 Listen to Digit
    </button>
    """,

    css="""

    button {
        width: 100%;
        padding: 14px;
        background: #202D49;
        color: #C4B5FD;
        border: 1px solid #53457F;
        border-radius: 12px;
        font-size: 15px;
        font-weight: 600;
        cursor: pointer;
    }

    button:hover {
        background: #31265A;
    }

    """,

    js="""

    export default function(component) {

        const {parentElement, data} = component;

        const button =
            parentElement.querySelector("#speak");

        if (!window.speechSynthesis) {

            button.textContent =
                "Voice unavailable in this browser";

            button.disabled = true;

            return;
        }

        button.onclick = function() {

            window.speechSynthesis.cancel();

            const speech =
                new SpeechSynthesisUtterance(
                    data.word
                );

            speech.lang = "en-US";

            speech.rate = 0.85;

            speech.pitch = 1;

            window.speechSynthesis.speak(
                speech
            );
        };
    }

    """
)


# Image preprocessing
def preprocess_image(image_data):

    encoded = image_data.split(",")[1]

    image_bytes = base64.b64decode(encoded)

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("L")

    bbox = image.getbbox()

    if bbox is None:
        return None

    left, top, right, bottom = bbox

    width = right - left
    height = bottom - top

    # Reject very small drawings
    if max(width, height) < 45:
        return "small"

    # Detect incomplete drawings
    if (
        left <= 2
        or top <= 2
        or right >= image.width - 2
        or bottom >= image.height - 2
    ):
        return "boundary"

    image = image.crop(bbox)

    # Detect separated digits
    pixels_array = np.array(image)

    occupied_columns = np.any(
        pixels_array > 50,
        axis=0
    )

    gap = 0
    max_gap = 0

    for column in occupied_columns:

        if not column:

            gap += 1
            max_gap = max(max_gap, gap)

        else:

            gap = 0

    if max_gap > image.width * 0.15:
        return "multiple"

    # Preserve original proportions
    scale = min(
        160 / image.width,
        218 / image.height
    )

    new_width = max(
        1, round(image.width * scale)
    )

    new_height = max(
        1, round(image.height * scale)
    )

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Center digit
    background = Image.new(
        "L", (240, 240), 0
    )

    x = (240 - new_width) // 2
    y = (240 - new_height) // 2

    background.paste(image, (x, y))

    # Resize to model input
    image = background.resize(
        (8, 8),
        Image.Resampling.LANCZOS
    )

    pixels = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    # Normalize brightness
    if pixels.max() > 0:

        pixels = pixels / pixels.max()

    return pixels


# Prediction using five image variations
def predict_digit(model, pixels):

    variations = [pixels]

    padded = np.pad(
        pixels,
        1,
        mode="constant"
    )

    positions = [
        (0, 1),
        (0, -1),
        (1, 0),
        (-1, 0)
    ]

    for dy, dx in positions:

        shifted = padded[
            1 + dy:9 + dy,
            1 + dx:9 + dx
        ]

        adjusted = (
            0.75 * pixels
            + 0.25 * shifted
        )

        variations.append(adjusted)

    tensor = torch.tensor(
        np.array(variations),
        dtype=torch.float32
    ).reshape(-1, 64)

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        average_probabilities = probabilities.mean(
            dim=0
        )

    return average_probabilities.numpy()


# Main Try AI page
def show_try_ai():

    model = load_model()

    pixels = None
    probabilities = None

    st.html("""
        <div class="hero">

            <div class="badge">
                LIVE HANDWRITING RECOGNITION
            </div>

            <h1>
                Draw it.
                <span class="gradient-text">
                    Discover it.
                </span>
            </h1>

            <p>
                Write a digit from 0 to 9 and let
                DigitSense AI recognize your handwriting,
                spell the number and pronounce it.
            </p>

        </div>
    """)

    left, right = st.columns([1, 1])


    # Drawing section
    with left:

        st.html("""
            <div class="section-title">
                ✏️ Drawing Studio
            </div>
        """)

        result = drawing_canvas(
            key="digit_canvas",
            on_image_change=lambda: None
        )

        st.html("""
            <div style="
                background:#111A2C;
                padding:20px;
                border-radius:16px;
                border:1px solid #263451;
                color:#ABBBD4;
                font-size:14px;
                line-height:2;
                margin-top:10px;
            ">

                <div style="
                    color:#C4B5FD;
                    font-size:16px;
                    font-weight:700;
                    margin-bottom:6px;
                ">
                    💡 Drawing Tips
                </div>

                • Draw only one digit at a time<br>
                • Keep your digit inside the dotted guide<br>
                • Draw clearly and avoid touching edges<br>
                • Use Undo to remove your last stroke

            </div>
        """)


    # Prediction section
    with right:

        st.html("""
            <div class="section-title">
                ✨ Recognition Result
            </div>
        """)

        image_data = getattr(
            result, "image", None
        )

        if image_data:

            pixels = preprocess_image(
                image_data
            )

            if pixels is None:

                st.warning(
                    "Please draw a digit first."
                )

                return

            if isinstance(pixels, str):

                messages = {

                    "multiple":
                    "Multiple separated shapes detected. "
                    "Please draw only one digit from 0 to 9.",

                    "small":
                    "Your digit is too small. "
                    "Please draw a larger digit.",

                    "boundary":
                    "Your drawing touches the edge. "
                    "Please redraw it inside the dotted guide."
                }

                st.warning(messages[pixels])

                return

            probabilities = predict_digit(
                model, pixels
            )

            prediction = int(
                np.argmax(probabilities)
            )

            confidence = float(
                probabilities[prediction] * 100
            )

            word = DIGIT_NAMES[prediction]


            # Confidence categories
            if confidence >= 90:

                status = "High Confidence"

                color = "#34D399"

                message = (
                    f"I think you wrote the digit "
                    f"{word.title()}."
                )

            elif confidence >= 70:

                status = "Moderate Confidence"

                color = "#FBBF24"

                message = (
                    f"This looks like the digit "
                    f"{word.title()}."
                )

            else:

                status = "Low Confidence"

                color = "#FB7185"

                message = (
                    f"My best guess is "
                    f"{word.title()}, but I am unsure."
                )


            # Prediction card
            st.html(f"""
                <div style="
                    background:linear-gradient(
                        145deg,#171F39,#261B46
                    );

                    border:1px solid #58458B;

                    border-radius:24px;

                    padding:28px;

                    text-align:center;

                    box-shadow:0 10px 35px #00000020;
                ">

                    <div style="
                        color:#C4B5FD;
                        font-size:13px;
                        letter-spacing:3px;
                        font-weight:600;
                    ">
                        PREDICTED DIGIT
                    </div>

                    <div style="
                        font-size:100px;
                        font-weight:800;
                        line-height:1.25;
                        color:#A78BFA;
                    ">
                        {prediction}
                    </div>

                    <div style="
                        font-size:32px;
                        font-weight:800;
                        letter-spacing:7px;
                        color:#FFFFFF;
                        margin-bottom:14px;
                    ">
                        {word}
                    </div>

                    <div style="
                        color:#CBD5E1;
                        font-size:16px;
                        margin-bottom:18px;
                    ">
                        {message}
                    </div>

                    <div style="
                        font-size:28px;
                        color:{color};
                        font-weight:700;
                    ">
                        {confidence:.2f}%
                    </div>

                    <div style="
                        color:{color};
                        font-size:14px;
                        margin-top:6px;
                        font-weight:600;
                    ">
                        ● {status}
                    </div>

                </div>
            """)

            st.write("")

            st.progress(
                min(confidence / 100, 1.0)
            )


            # Voice pronunciation
            speak_digit(
                data={"word": word.lower()},
                key="speak_prediction"
            )


            if confidence < 70:

                st.warning(
                    "The model is uncertain. "
                    "Try drawing the digit again."
                )


            # Top three predictions
            st.html("""
                <div class="section-title">
                    Top 3 Predictions
                </div>
            """)

            top_three = np.argsort(
                probabilities
            )[::-1][:3]

            for rank, digit in enumerate(top_three):

                score = float(
                    probabilities[digit] * 100
                )

                bar_color = (
                    "#2DD4BF"
                    if rank == 0
                    else "#8B5CF6"
                )

                st.html(f"""
                    <div style="
                        background:#111A2C;
                        padding:15px 18px;
                        border-radius:13px;
                        margin-bottom:10px;
                        border:1px solid #25324C;
                    ">

                        <div style="
                            display:flex;
                            justify-content:space-between;
                            margin-bottom:10px;
                            color:#E2E8F0;
                            font-weight:600;
                        ">

                            <span>
                                {digit} — {DIGIT_NAMES[digit]}
                            </span>

                            <span style="
                                color:{bar_color};
                            ">
                                {score:.2f}%
                            </span>

                        </div>

                        <div style="
                            background:#26334A;
                            border-radius:10px;
                            height:8px;
                            overflow:hidden;
                        ">

                            <div style="
                                background:{bar_color};
                                width:{score}%;
                                height:100%;
                                border-radius:10px;
                            ">
                            </div>

                        </div>

                    </div>
                """)


        # Empty prediction card
        else:

            st.html("""
                <div style="
                    background:linear-gradient(
                        145deg,#111A2C,#19182F
                    );
                    border:2px dashed #4C4470;
                    border-radius:24px;
                    padding:75px 20px;
                    text-align:center;
                ">

                    <div style="
                        font-size:90px;
                        font-weight:800;
                        color:#8173A9;
                    ">
                        ?
                    </div>

                    <div style="
                        font-size:23px;
                        color:white;
                        font-weight:700;
                    ">
                        Ready to recognize
                    </div>

                    <p style="
                        color:#94A3B8;
                        font-size:15px;
                        line-height:1.8;
                    ">
                        Draw a handwritten digit and
                        click Predict Digit.
                    </p>

                    <div style="
                        color:#A78BFA;
                        font-size:18px;
                        letter-spacing:5px;
                        margin-top:25px;
                    ">
                        0 1 2 3 4 5 6 7 8 9
                    </div>

                </div>
            """)


    # User feedback
    if probabilities is not None:

        st.html("""
            <div class="section-title">
                Was the prediction correct?
            </div>
        """)

        drawing_id = hashlib.sha256(
            image_data.encode()
        ).hexdigest()[:16]

        feedback = st.radio(
            "Your feedback",
            ["Correct", "Incorrect"],
            index=None,
            horizontal=True,
            key=f"feedback_{drawing_id}"
        )

        if feedback == "Correct":

            st.success(
                f"Great! DigitSense AI recognized "
                f"your digit {word.title()}."
            )

        elif feedback == "Incorrect":

            actual_digit = st.selectbox(
                "Which digit did you actually write?",
                options=list(range(10)),
                index=None,
                key=f"actual_{drawing_id}"
            )

            if actual_digit is not None:

                st.info(
                    f"You wrote {actual_digit} "
                    f"({DIGIT_NAMES[actual_digit]}). "
                    f"The AI predicted {prediction} "
                    f"({word})."
                )

        st.caption(
            "Feedback is for this session only. "
            "It does not retrain the model."
        )


        # Confidence graph
        st.html("""
            <div class="section-title">
                📊 Prediction Analysis
            </div>
        """)

        colors = [
            "#2DD4BF" if digit == prediction
            else "#8B5CF6"
            for digit in range(10)
        ]

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=list(range(10)),

                y=probabilities * 100,

                marker_color=colors,

                text=[
                    f"{value * 100:.1f}%"
                    for value in probabilities
                ],

                textposition="outside",

                hovertemplate=(
                    "Digit: %{x}<br>"
                    "Confidence: %{y:.2f}%"
                    "<extra></extra>"
                )
            )
        )

        fig.update_layout(

            height=380,

            paper_bgcolor="#111A2C",

            plot_bgcolor="#111A2C",

            font=dict(
                color="#E2E8F0",
                size=13
            ),

            xaxis=dict(
                title="Digit",
                tickmode="linear",
                dtick=1
            ),

            yaxis=dict(
                title="Confidence (%)",
                range=[0, 115],
                gridcolor="#26334A"
            ),

            margin=dict(
                l=40,
                r=30,
                t=40,
                b=50
            )
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


        # Original vs processed image
        st.html("""
            <div class="section-title">
                How AI Sees Your Handwriting
            </div>
        """)

        col1, col2, col3 = st.columns(
            [1, 1, 1]
        )

        with col1:

            st.html("""
                <h4 style="color:#C4B5FD;">
                    Original Drawing
                </h4>
            """)

            encoded = image_data.split(",")[1]

            original_image = Image.open(
                io.BytesIO(
                    base64.b64decode(encoded)
                )
            )

            st.image(
                original_image,
                width=220
            )

            st.caption(
                "Original 320 × 320 canvas"
            )

        with col2:

            st.html("""
                <h4 style="color:#C4B5FD;">
                    Processed Image
                </h4>
            """)

            processed_image = Image.fromarray(
                (pixels * 255).astype(np.uint8)
            )

            processed_image = processed_image.resize(
                (220, 220),
                Image.Resampling.NEAREST
            )

            st.image(
                processed_image,
                width=220
            )

            st.caption(
                "8 × 8 pixels • 64 input features"
            )

        with col3:

            st.html("""
                <h4 style="color:#C4B5FD;">
                    Final Prediction
                </h4>
            """)

            st.html(f"""
                <div style="
                    background:#151D35;
                    border:1px solid #574487;
                    border-radius:18px;
                    height:220px;
                    display:flex;
                    flex-direction:column;
                    justify-content:center;
                    align-items:center;
                    max-width:220px;
                ">

                    <div style="
                        font-size:80px;
                        color:#A78BFA;
                        font-weight:800;
                    ">
                        {prediction}
                    </div>

                    <div style="
                        font-size:20px;
                        color:white;
                        letter-spacing:3px;
                        font-weight:700;
                    ">
                        {word}
                    </div>

                </div>
            """)

            st.caption(
                "Neural network prediction"
            )

        st.write("")

        st.caption(
            "Confidence scores compare the ten digit "
            "classes. Even high-confidence predictions "
            "can occasionally be incorrect."
        )