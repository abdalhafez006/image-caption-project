# Image Captioning Application

A beginner-friendly Python image captioning app. Upload an image, click "Predict", and the app sends the image to Qwen through the Hugging Face Inference API to generate a one-sentence description.

## Features

- Tkinter desktop GUI in `app.py`
- Streamlit web app in `streamlit_app.py`
- Flask web app in `flask_app.py`
- Image preview before captioning
- Hugging Face hosted inference, so no local model download is required
- Graceful handling for missing images and missing Hugging Face tokens

## Technology Stack

- Python 3.8+
- Tkinter
- Streamlit
- Flask
- Hugging Face Inference API
- Qwen/Qwen3.6-35B-A3B:featherless-ai
- Pillow
- python-dotenv

## Setup

Create and activate a virtual environment:

```powershell
cd "path\to\image-caption-project"
python -m venv venv
venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create or update `.env`:

```env
HF_TOKEN=your_huggingface_token_here
MODEL_NAME=Qwen/Qwen3.6-35B-A3B:featherless-ai
```

Get a Hugging Face token from:

```text
https://huggingface.co/settings/tokens
```

## Run

Desktop app:

```powershell
python app.py
```

Streamlit app:

```powershell
streamlit run streamlit_app.py
```

Flask app:

```powershell
python -B flask_app.py
```

Then open:

```text
http://127.0.0.1:5000
```

## How To Use

1. Upload an image file.
2. Preview the selected image.
3. Click "Predict" or "Predict Caption".
4. Read the generated caption.
5. Clear the app to start over.

## Notes

- Internet access is required for caption generation.
- The app does not download or run a large model locally.
- Supported image formats: JPG, JPEG, PNG, GIF, BMP.
- You can change `MODEL_NAME` in `.env` to another Hugging Face chat-completions model that supports image input.
