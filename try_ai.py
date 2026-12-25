import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
import base64
import io
import hashlib

from PIL import Image
from mnist_model import MNISTClassifier


DIGIT_NAMES = [
    "ZERO", "ONE", "TWO", "THREE",
    "FOUR", "FIVE", "SIX", "SEVEN",
    "EIGHT", "NINE"
]


# Load MNIST model
@st.cache_resource
def load_model():

    checkpoint = torch.load(
        "mnist_models/best_model.pth",
        map_location="cpu",
        weights_only=True
    )

    model = MNISTClassifier(
        hidden_size=checkpoint["hidden_size"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


# Drawing canvas
drawing_canvas = st.components.v2.component(

    "mnist_drawing_canvas",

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

        let activePointer = null;


        function drawCanvas(context, showGuide) {

            context.fillStyle = "black";

            context.fillRect(0, 0, 320, 320);

            if (showGuide) {

                context.strokeStyle = "#393452";

                context.lineWidth = 1;

                context.setLineDash([5, 6]);

                context.strokeRect(
                    32, 20, 256, 280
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
                "Click Predict Digit to update.";
        };


        canvas.onpointermove = function(event) {

            if (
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

                activePointer = null;
            }
        }


        canvas.onpointerup = stopDrawing;

        canvas.onpointercancel = stopDrawing;

        canvas.onlostpointercapture = stopDrawing;


        parentElement.querySelector(
            "#clear"
        ).onclick = function() {

            strokes.length = 0;

            activePointer = null;

            drawCanvas(ctx, true);

            setStateValue("image", "");

            parentElement.querySelector(
                "#hint"
            ).textContent = "";
        };


        parentElement.querySelector(
            "#undo"
        ).onclick = function() {

            strokes.pop();

            activePointer = null;

            drawCanvas(ctx, true);

            setStateValue("image", "");

            parentElement.querySelector(
                "#hint"
            ).textContent = "Last stroke removed.";
        };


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

    "mnist_digit_voice",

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
                "Speech unavailable";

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

            window.speechSynthesis.speak(speech);
        };
    }

    """
)


# MNIST image preprocessing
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

    if max(width, height) < 38:
        return "small"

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

    occupied = np.any(
        pixels_array > 50,
        axis=0
    )

    gap = 0
    max_gap = 0

    for column in occupied:

        if not column:

            gap += 1
            max_gap = max(max_gap, gap)

        else:

            gap = 0

    if max_gap > image.width * 0.05:
        return "multiple"

    # Fit digit into 20 x 20 area
    scale = 20 / max(image.size)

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

    # Calculate center of mass
    weights = np.array(
        image,
        dtype=np.float32
    )

    y, x = np.indices(weights.shape)

    center_x = np.average(
        x, weights=weights
    )

    center_y = np.average(
        y, weights=weights
    )

    offset_x = round(13.5 - center_x)

    offset_y = round(13.5 - center_y)

    offset_x = max(
        0, min(28 - new_width, offset_x)
    )

    offset_y = max(
        0, min(28 - new_height, offset_y)
    )

    # Create MNIST-sized image
    background = Image.new(
        "L", (28, 28), 0
    )

    background.paste(
        image, (offset_x, offset_y)
    )

    # Normalize pixel values
    pixels = np.array(
        background,
        dtype=np.float32
    ) / 255.0

    return pixels


# Predict digit
def predict_digit(model, pixels):

    tensor = torch.tensor(
        pixels,
        dtype=torch.float32
    ).reshape(1, 784)

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )[0]

    return probabilities.numpy()


# Main prediction page
def show_try_ai():

    model = load_model()

    pixels = None

    probabilities = None

    st.html("""
        <div class="hero">

            <div class="badge">
                MNIST · LIVE RECOGNITION
            </div>

            <h1>
                Draw it.
                <span class="gradient-text">
                    Discover it.
                </span>
            </h1>

            <p>
                Draw a digit from 0 to 9 and let
                DigitSense AI recognize your handwriting,
                spell the number and pronounce it.
            </p>

        </div>
    """)

    left, right = st.columns([1, 1])


    with left:

        st.html("""
            <div class="section-title">
                ✏️ Drawing Studio
            </div>
        """)

        result = drawing_canvas(
            key="mnist_canvas",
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
            ">

                <b style="color:#C4B5FD;">
                    💡 Drawing Tips
                </b><br>

                • Draw one digit at a time<br>
                • Keep it inside the dotted guide<br>
                • Avoid touching the edges<br>
                • Use Undo to correct your drawing

            </div>
        """)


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
                    "Please draw only one digit.",

                    "small":
                    "Please draw a larger digit.",

                    "boundary":
                    "Your drawing touches the edge. "
                    "Please redraw it inside the guide."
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


            if confidence >= 90:

                status = "High Confidence"

                color = "#34D399"

                message = (
                    f"I think you wrote "
                    f"the digit {word.title()}."
                )

            elif confidence >= 70:

                status = "Moderate Confidence"

                color = "#FBBF24"

                message = (
                    f"This looks like "
                    f"{word.title()}."
                )

            else:

                status = "Low Confidence"

                color = "#FB7185"

                message = (
                    f"My best guess is "
                    f"{word.title()}, but I am unsure."
                )


            st.html(f"""
                <div style="
                    background:linear-gradient(
                        145deg,#171F39,#261B46
                    );

                    border:1px solid #58458B;

                    border-radius:24px;

                    padding:28px;

                    text-align:center;
                ">

                    <div style="
                        color:#C4B5FD;
                        font-size:13px;
                        letter-spacing:3px;
                    ">
                        PREDICTED DIGIT
                    </div>

                    <div style="
                        font-size:100px;
                        font-weight:800;
                        color:#A78BFA;
                        line-height:1.25;
                    ">
                        {prediction}
                    </div>

                    <div style="
                        font-size:32px;
                        font-weight:800;
                        letter-spacing:7px;
                        color:white;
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
                    ">
                        ● {status}
                    </div>

                </div>
            """)

            st.write("")

            st.progress(
                min(confidence / 100, 1.0)
            )

            speak_digit(
                data={"word": word.lower()},
                key="mnist_speech"
            )

            if confidence < 70:

                st.warning(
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
                        padding:15px;
                        border-radius:13px;
                        margin-bottom:10px;
                        border:1px solid #25324C;
                    ">

                        <div style="
                            display:flex;
                            justify-content:space-between;
                            margin-bottom:10px;
                            color:#E2E8F0;
                        ">

                            <span>
                                {digit} — {DIGIT_NAMES[digit]}
                            </span>

                            <span style="color:{bar_color};">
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
                            ">
                            </div>

                        </div>

                    </div>
                """)

        else:

            st.html("""
                <div style="
                    background:#111A2C;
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

                    <p style="color:#94A3B8;">
                        Draw a digit and click Predict Digit.
                    </p>

                    <div style="
                        color:#A78BFA;
                        font-size:18px;
                        letter-spacing:5px;
                    ">
                        0 1 2 3 4 5 6 7 8 9
                    </div>

                </div>
            """)


    if probabilities is not None:

        # User feedback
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
                f"DigitSense recognized "
                f"{word.title()} correctly!"
            )

        elif feedback == "Incorrect":

            actual = st.selectbox(
                "Which digit did you write?",
                list(range(10)),
                index=None,
                key=f"actual_{drawing_id}"
            )

            if actual is not None:

                st.info(
                    f"You wrote {DIGIT_NAMES[actual]}. "
                    f"AI predicted {word}."
                )

        st.caption(
            "Feedback is temporary and does not "
            "retrain the model."
        )


        # Confidence graph
        st.html("""
            <div class="section-title">
                Prediction Analysis
            </div>
        """)

        colors = [
            "#2DD4BF" if i == prediction
            else "#8B5CF6"
            for i in range(10)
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

                textposition="outside"
            )
        )

        fig.update_layout(

            height=380,

            paper_bgcolor="#111A2C",

            plot_bgcolor="#111A2C",

            font=dict(color="#E2E8F0"),

            xaxis=dict(
                title="Digit",
                dtick=1
            ),

            yaxis=dict(
                title="Confidence (%)",
                range=[0, 115],
                gridcolor="#26334A"
            )
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


        # Original and processed images
        st.html("""
            <div class="section-title">
                How AI Sees Your Handwriting
            </div>
        """)

        col1, col2, col3 = st.columns(3)

        with col1:

            original = Image.open(
                io.BytesIO(
                    base64.b64decode(
                        image_data.split(",")[1]
                    )
                )
            )

            st.image(
                original,
                width=220,
                caption="Original Drawing"
            )

        with col2:

            processed = Image.fromarray(
                (pixels * 255).astype(np.uint8)
            )

            processed = processed.resize(
                (220, 220),
                Image.Resampling.NEAREST
            )

            st.image(
                processed,
                width=220,
                caption="28 × 28 MNIST Input"
            )

        with col3:

            st.html(f"""
                <div style="
                    background:#151D35;
                    border:1px solid #574487;
                    border-radius:18px;
                    height:220px;
                    max-width:220px;
                    display:flex;
                    flex-direction:column;
                    justify-content:center;
                    align-items:center;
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
                    ">
                        {word}
                    </div>

                </div>
            """)

            st.caption("Final Prediction")

        st.caption(
            "Confidence represents the model's score "
            "and does not guarantee correctness."
        )