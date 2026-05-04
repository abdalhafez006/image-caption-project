import base64
import io
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from dotenv import load_dotenv
from flask import Flask, render_template, request
from huggingface_hub import InferenceClient
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env", override=True)

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen3.6-35B-A3B:featherless-ai")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "gif", "bmp"}

app = Flask(__name__)
client = None


def get_hf_client():
    """
    Create the Hugging Face Inference API client once.
    """
    global client

    if client is None:
        hf_token = os.getenv("HF_TOKEN")

        if not hf_token or hf_token == "your_huggingface_token_here":
            raise ValueError("Set HF_TOKEN in your .env file before generating captions.")

        client = InferenceClient(api_key=hf_token)

    return client


def allowed_file(filename):
    """
    Return True when the uploaded filename has a supported image extension.
    """
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_data_url(image):
    """
    Convert a PIL image to a data URL for the Hugging Face chat API.
    """
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG")
    encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded_image}"


def image_to_preview_url(image):
    """
    Convert a PIL image to a compact data URL for browser preview.
    """
    preview = image.convert("RGB")
    preview.thumbnail((640, 420), Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=88)
    encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/jpeg;base64,{encoded_image}"


def generate_caption(image):
    """
    Generate a one-sentence caption for the uploaded image.
    """
    hf_client = get_hf_client()
    completion = hf_client.chat.completions.create(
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


@app.route("/", methods=["GET", "POST"])
def index():
    caption = None
    error = None
    preview_url = None
    image_info = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")

        if uploaded_file is None or uploaded_file.filename == "":
            error = "Please choose an image first."
        elif not allowed_file(uploaded_file.filename):
            error = "Supported formats are JPG, JPEG, PNG, GIF, and BMP."
        else:
            try:
                image = Image.open(uploaded_file.stream)
                image.load()

                preview_url = image_to_preview_url(image)
                image_info = f"{image.width}x{image.height} pixels | Format: {image.format or 'Unknown'}"
                caption = generate_caption(image)
            except Exception as exc:
                error = f"Failed to generate caption: {exc}"

    return render_template(
        "index.html",
        caption=caption,
        error=error,
        preview_url=preview_url,
        image_info=image_info,
        model_name=MODEL_NAME,
    )


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False)
