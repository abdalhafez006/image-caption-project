import base64
import io
import os

import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from PIL import Image
from pathlib import Path

# Load environment variables
APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env", override=True)

# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="Image Captioning App",
    page_icon="image",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
    <style>
        body {
            background-color: #f0f2f6;
        }
        .main {
            max-width: 800px;
            margin: 0 auto;
        }
        .stTitle {
            color: #1f77b4;
            text-align: center;
        }
        .caption-box {
            background-color: #e8f5e9;
            color: #000000 !important;
            padding: 20px;
            border-radius: 10px;
            border-left: 4px solid #4CAF50;
            margin-top: 20px;
        }
        .caption-box h4,
        .caption-box p,
        .generated-caption {
            color: #000000 !important;
        }
        .info-box {
            background-color: #e3f2fd;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #2196F3;
            margin-top: 20px;
            font-size: 14px;
        }
    </style>
""", unsafe_allow_html=True)

# ==================== MODEL CONFIGURATION ====================
def get_setting(name, default=None):
    """
    Read settings from Streamlit Secrets first, then local environment variables.
    """
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass

    return os.getenv(name, default)


MODEL_NAME = get_setting("MODEL_NAME", "Qwen/Qwen3.6-35B-A3B:featherless-ai")

# ==================== UTILITY FUNCTIONS ====================
@st.cache_resource
def load_hf_client():
    """
    Create the Hugging Face Inference API client once and cache it.
    """
    hf_token = get_setting("HF_TOKEN")

    if not hf_token or hf_token == "your_huggingface_token_here":
        st.error("Set HF_TOKEN in Streamlit Secrets or your local .env file before generating captions.")
        return None

    return InferenceClient(api_key=hf_token)


def image_to_data_url(image):
    """
    Convert a PIL image to a data URL for the Hugging Face chat API.
    """
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG")
    encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded_image}"


def generate_caption(image):
    """
    Generate a caption for the given image using the Hugging Face Inference API.
    """
    try:
        client = load_hf_client()

        if client is None:
            return None

        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe this image in one sentence."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_to_data_url(image)
                            }
                        }
                    ]
                }
            ],
        )

        return completion.choices[0].message.content

    except Exception as e:
        error_text = str(e)

        if "401 Unauthorized" in error_text or "Invalid username or password" in error_text:
            st.error(
                "Hugging Face rejected the token. Check that HF_TOKEN is a valid token in "
                "Streamlit Secrets and that it has access to Inference Providers."
            )
        else:
            st.error(f"Error generating caption: {error_text}")

        return None


# ==================== MAIN UI ====================
st.title("Image Captioning App")
st.markdown("---")
st.markdown(
    """
    Upload an image and let AI generate a description for you.
    Powered by Qwen through the Hugging Face Inference API.
    """
)

# ==================== FILE UPLOADER ====================
st.markdown("### Step 1: Upload Your Image")
uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["jpg", "jpeg", "png", "gif", "bmp"],
    help="Supported formats: JPG, JPEG, PNG, GIF, BMP"
)

if uploaded_file is not None:
    st.markdown("### Step 2: Preview Your Image")
    image = Image.open(uploaded_file)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(image, use_column_width=True, caption="Your uploaded image")

    st.info(
        f"Image Info: {image.width}x{image.height} pixels | "
        f"Format: {image.format}"
    )

    st.markdown("### Step 3: Generate Caption")

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button(
            "Predict Caption",
            use_container_width=True,
            type="primary",
            help="Click to generate AI caption"
        )

    if predict_button:
        with st.spinner("Generating caption... Please wait"):
            caption = generate_caption(image)

            if caption:
                st.markdown("### Generated Caption")
                st.markdown(
                    f"""
                    <div class="caption-box">
                        <h4 style="color: #000000; margin: 0;">Caption:</h4>
                        <p class="generated-caption" style="font-size: 16px; color: #000000 !important; margin: 10px 0 0 0;">
                            {caption}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.button(
                    "Copy Caption",
                    on_click=lambda: st.write(caption),
                    key="copy_caption"
                )

else:
    st.markdown("### Step 2: Preview Your Image")
    st.info("Upload an image above to see it here")

# ==================== INFO SECTION ====================
st.markdown("---")

with st.expander("How does it work?"):
    st.markdown("""
        Image captioning uses artificial intelligence to analyze images and generate human-readable descriptions.

        This app uses Qwen through Hugging Face to:
        - Analyze visual features in images
        - Understand relationships between objects
        - Generate natural language descriptions

        How to use:
        1. Upload an image (JPG, PNG, GIF, BMP)
        2. Click "Predict Caption"
        3. Wait for the AI to generate a description
        4. Copy the caption if needed
    """)

with st.expander("Technical Details"):
    st.markdown(f"""
        Model: {MODEL_NAME}

        Backend: Hugging Face Inference API

        Supported Formats: JPG, JPEG, PNG, GIF, BMP
    """)

# ==================== FOOTER ====================
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666; font-size: 12px; margin-top: 20px;">
        <p>Powered by Streamlit | Hugging Face Inference API</p>
        <p>Created for Image Captioning</p>
    </div>
    """,
    unsafe_allow_html=True
)
