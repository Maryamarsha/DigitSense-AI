import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
import base64
import io

from PIL import Image
from model import DigitClassifier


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


# Drawing canvas
drawing_canvas = st.components.v2.component(
    "digit_drawing_canvas",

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

            <button id="clear">
                Clear
            </button>

        </div>

    </div>
    """,

    css="""
    .drawing-area {
        width: 100%;
        text-align: center;
        padding: 10px 0;
    }

    canvas {
        background: #000000;
        border: 2px solid #8B5CF6;
        border-radius: 18px;
        width: min(320px, 95%);
        height: auto;
        cursor: crosshair;
        touch-action: none;
        box-shadow: 0 0 25px #8B5CF625;
    }

    .buttons {
        display: flex;
        justify-content: center;
        gap: 12px;
        margin-top: 18px;
    }

    button {
        padding: 13px 25px;
        border: none;
        border-radius: 12px;
        font-size: 15px;
        font-weight: 600;
        cursor: pointer;
        color: white;
    }

    #predict {
        background: linear-gradient(
            90deg, #7C3AED, #4F46E5
        );
    }

    #clear {
        background: #253149;
    }

    button:hover {
        opacity: 0.85;
    }
    """,

    js="""
    export default function(component) {

        const {parentElement, setStateValue} = component;

        const canvas = parentElement.querySelector("#board");
        const ctx = canvas.getContext("2d");

        if (!canvas.dataset.ready) {
            ctx.fillStyle = "black";
            ctx.fillRect(0, 0, 320, 320);
            canvas.dataset.ready = "true";
        }

        ctx.strokeStyle = "white";
        ctx.lineWidth = 26;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        let drawing = false;

        function position(event) {

            const rect = canvas.getBoundingClientRect();

            return {
                x: (event.clientX - rect.left)
                    * canvas.width / rect.width,

                y: (event.clientY - rect.top)
                    * canvas.height / rect.height
            };
        }

        canvas.onpointerdown = function(event) {

            drawing = true;

            canvas.setPointerCapture(event.pointerId);

            const p = position(event);

            ctx.beginPath();
            ctx.moveTo(p.x, p.y);
        };

        canvas.onpointermove = function(event) {

            if (!drawing) return;

            const p = position(event);

            ctx.lineTo(p.x, p.y);
            ctx.stroke();
        };

        canvas.onpointerup = function() {

            drawing = false;
            ctx.closePath();
        };

        canvas.onpointercancel = function() {
            drawing = false;
        };

        parentElement.querySelector("#clear").onclick =
        function() {

            ctx.fillStyle = "black";
            ctx.fillRect(0, 0, 320, 320);

            setStateValue("image", "");
        };

        parentElement.querySelector("#predict").onclick =
        function() {

            const image = canvas.toDataURL("image/png");

            setStateValue("image", image);
        };
    }
    """
)


# Prepare image for neural network
def preprocess_image(image_data):

    encoded = image_data.split(",")[1]

    image_bytes = base64.b64decode(encoded)

    image = Image.open(
        io.BytesIO(image_bytes)
    ).convert("L")

    bbox = image.getbbox()

    if bbox is None:
        return None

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
    image.thumbnail(
        (150, 216),
        Image.Resampling.LANCZOS
    )

    background = Image.new(
        "L", (240, 240), 0
    )

    x = (240 - image.width) // 2
    y = (240 - image.height) // 2

    background.paste(image, (x, y))

    # Resize to dataset dimensions
    image = background.resize(
        (8, 8),
        Image.Resampling.LANCZOS
    )

    pixels = np.array(
        image, dtype=np.float32
    ) / 255.0

    # Improve brightness of the digit
    if pixels.max() > 0:
        pixels = pixels / pixels.max()

    return pixels


# Display Try AI page
def show_try_ai():

    model = load_model()

    st.html("""
        <div class="hero">

            <div class="badge">
                INTERACTIVE AI
            </div>

            <h1>
                Draw a digit.<br>
                <span class="gradient-text">
                    Let AI recognize it.
                </span>
            </h1>

            <p>
                Draw a single digit from 0 to 9
                inside the canvas and discover
                what the neural network predicts.
            </p>

        </div>
    """)

    left, right = st.columns([1, 1])

    with left:

        st.html("""
            <div class="section-title">
                Drawing Canvas
            </div>
        """)

        result = drawing_canvas(
            key="digit_canvas",
            on_image_change=lambda: None
        )

        st.caption(
            "Draw one large, clear digit in the center."
        )

    with right:

        st.html("""
            <div class="section-title">
                AI Prediction
            </div>
        """)

        image_data = getattr(result, "image", None)

        if image_data:

            pixels = preprocess_image(image_data)
            if isinstance(pixels, str):

                st.warning(
                    "Please draw only ONE digit "
                    "between 0 and 9."
                )

                return

            if pixels is None:

                st.warning(
                    "Please draw a digit first."
                )

                return

            input_tensor = torch.tensor(
                pixels,
                dtype=torch.float32
            ).reshape(1, 64)

            with torch.no_grad():

                output = model(input_tensor)

                probabilities = torch.softmax(
                    output, dim=1
                )[0].numpy()

            prediction = int(
                np.argmax(probabilities)
            )

            confidence = float(
                probabilities[prediction] * 100
            )

            st.html(f"""
                <div style="
                    background: linear-gradient(
                        145deg,#171F39,#20183D
                    );
                    border:1px solid #59408C;
                    border-radius:22px;
                    padding:24px;
                    text-align:center;
                ">

                    <div style="
                        color:#C4B5FD;
                        font-size:14px;
                        letter-spacing:2px;
                    ">
                        PREDICTED DIGIT
                    </div>

                    <div style="
                        font-size:100px;
                        font-weight:800;
                        color:#A78BFA;
                        line-height:1.3;
                    ">
                        {prediction}
                    </div>

                    <div style="
                        color:#34D399;
                        font-size:24px;
                        font-weight:700;
                    ">
                        {confidence:.2f}% Confidence
                    </div>

                </div>
            """)

            st.write("")

            st.progress(
                min(confidence / 100, 1.0)
            )

            if confidence < 60:

                st.warning(
                    "Low confidence. Try drawing "
                    "the digit more clearly."
                )

        else:

            st.html("""
                <div style="
                    background:#111A2C;
                    border:2px dashed #354669;
                    border-radius:22px;
                    padding:60px 20px;
                    text-align:center;
                ">

                    <div style="
                        font-size:85px;
                        color:#64748B;
                    ">
                        ?
                    </div>

                    <div style="
                        color:#A0AEC0;
                        font-size:16px;
                    ">
                        Waiting for your drawing
                    </div>

                    <p style="color:#64748B;">
                        Draw a digit and click Predict Digit
                    </p>

                </div>
            """)

    # Confidence chart
    if image_data and pixels is not None:

        st.html("""
            <div class="section-title">
                Prediction Confidence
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

        st.html("""
            <div class="section-title">
                What the AI Sees
            </div>
        """)

        st.image(
            pixels,
            width=180,
            clamp=True,
            caption="Processed 8 × 8 image"
        )