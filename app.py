import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
import base64
import mimetypes
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR / ".env", override=True)

# ==================== CONFIGURATION ====================
# Hugging Face model name for image captioning
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen3.6-35B-A3B:featherless-ai")

# Maximum width and height for image preview
MAX_PREVIEW_WIDTH = 300
MAX_PREVIEW_HEIGHT = 300

# ==================== GLOBAL VARIABLES ====================
# Store the Hugging Face client globally (created once)
client = None
current_image_path = None
current_image = None


# ==================== UTILITY FUNCTIONS ====================
def load_hf_client():
    """
    Create the Hugging Face Inference API client once.
    """
    global client
    
    if client is None:
        try:
            hf_token = os.getenv("HF_TOKEN")

            if not hf_token or hf_token == "your_huggingface_token_here":
                messagebox.showerror(
                    "Hugging Face Token Missing",
                    "Set HF_TOKEN in your .env file before generating captions."
                )
                return False

            client = InferenceClient(api_key=hf_token)
            
            return True
        except Exception as e:
            messagebox.showerror("Client Error", f"Failed to create Hugging Face client: {str(e)}")
            return False
    
    return True


def image_file_to_data_url(image_path):
    """
    Convert a local image file to a data URL for the Hugging Face chat API.
    """
    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        mime_type = "image/jpeg"

    with open(image_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode("utf-8")

    return f"data:{mime_type};base64,{encoded_image}"


def resize_image_for_preview(image_path):
    """
    Resize image for preview display while maintaining aspect ratio.
    
    Args:
        image_path (str): Path to the image file
        
    Returns:
        PIL.Image: Resized image object
    """
    try:
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((MAX_PREVIEW_WIDTH, MAX_PREVIEW_HEIGHT), Image.Resampling.LANCZOS)
        return image
    except Exception as e:
        messagebox.showerror("Image Error", f"Failed to load image: {str(e)}")
        return None


def upload_image():
    """
    Open file dialog to select an image and display it in the preview.
    """
    global current_image_path, current_image
    
    # Open file dialog
    file_path = filedialog.askopenfilename(
        title="Select an Image",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png *.gif *.bmp"), ("All Files", "*.*")]
    )
    
    if file_path:
        current_image_path = file_path
        
        # Resize and display image
        current_image = resize_image_for_preview(file_path)
        
        if current_image:
            # Convert to PhotoImage for Tkinter
            photo = ImageTk.PhotoImage(current_image)
            image_label.config(image=photo, text="")
            image_label.image = photo  # Keep a reference to avoid garbage collection
            
            # Clear previous caption
            caption_label.config(text="")
            status_label.config(text=f"Image loaded: {Path(file_path).name}", fg="green")


def generate_caption():
    """
    Generate a caption for the selected image using the Hugging Face Inference API.
    Displays the caption in the caption_label.
    """
    global current_image_path
    
    # Check if an image is selected
    if current_image_path is None:
        messagebox.showwarning("No Image", "Please upload an image first.")
        return
    
    try:
        # Create the Hugging Face client if not already created
        if not load_hf_client():
            return
        
        # Update status
        status_label.config(text="Generating caption... Please wait.", fg="blue")
        root.update()

        image_url = image_file_to_data_url(current_image_path)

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
                                "url": image_url
                            }
                        }
                    ]
                }
            ],
        )

        caption = completion.choices[0].message.content
        
        # Display caption
        caption_label.config(text=f"Caption: {caption}", fg="black")
        status_label.config(text="Caption generated successfully!", fg="green")
        
    except Exception as e:
        messagebox.showerror("Prediction Error", f"Failed to generate caption: {str(e)}")
        status_label.config(text="Error generating caption", fg="red")


def clear_all():
    """
    Clear all inputs and outputs, reset the app to initial state.
    """
    global current_image_path, current_image
    
    current_image_path = None
    current_image = None
    
    image_label.config(image="", text="No image selected")
    image_label.image = None
    caption_label.config(text="")
    status_label.config(text="Ready", fg="black")


# ==================== GUI SETUP ====================
# Create main window
root = tk.Tk()
root.title("Image Captioning App")
root.geometry("600x750")
root.resizable(False, False)

# Configure style
root.config(bg="#f0f0f0")

# ==================== TITLE ====================
title_label = tk.Label(
    root,
    text="Image Captioning Application",
    font=("Arial", 18, "bold"),
    bg="#f0f0f0",
    fg="#333333"
)
title_label.pack(pady=20)

# ==================== SUBTITLE ====================
subtitle_label = tk.Label(
    root,
    text="Upload an image and click 'Predict' to generate a caption",
    font=("Arial", 10),
    bg="#f0f0f0",
    fg="#666666"
)
subtitle_label.pack(pady=5)

# ==================== BUTTON FRAME ====================
button_frame = tk.Frame(root, bg="#f0f0f0")
button_frame.pack(pady=10)

upload_button = tk.Button(
    button_frame,
    text="Upload Image",
    command=upload_image,
    font=("Arial", 11, "bold"),
    bg="#4CAF50",
    fg="white",
    padx=15,
    pady=10,
    cursor="hand2"
)
upload_button.pack(side=tk.LEFT, padx=5)

predict_button = tk.Button(
    button_frame,
    text="Predict",
    command=generate_caption,
    font=("Arial", 11, "bold"),
    bg="#2196F3",
    fg="white",
    padx=15,
    pady=10,
    cursor="hand2"
)
predict_button.pack(side=tk.LEFT, padx=5)

clear_button = tk.Button(
    button_frame,
    text="Clear",
    command=clear_all,
    font=("Arial", 11, "bold"),
    bg="#f44336",
    fg="white",
    padx=15,
    pady=10,
    cursor="hand2"
)
clear_button.pack(side=tk.LEFT, padx=5)

# ==================== IMAGE PREVIEW ====================
image_frame = tk.Frame(root, bg="white", relief=tk.SUNKEN, bd=2)
image_frame.pack(pady=20, padx=20, fill=tk.BOTH, expand=True)

image_label = tk.Label(
    image_frame,
    text="No image selected",
    font=("Arial", 12),
    bg="white",
    fg="#999999",
    height=10
)
image_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

# ==================== CAPTION DISPLAY ====================
caption_frame = tk.Frame(root, bg="#e8f5e9", relief=tk.SUNKEN, bd=1)
caption_frame.pack(pady=10, padx=20, fill=tk.X)

caption_label = tk.Label(
    caption_frame,
    text="",
    font=("Arial", 11),
    bg="#e8f5e9",
    fg="black",
    wraplength=500,
    justify=tk.LEFT
)
caption_label.pack(padx=10, pady=10, fill=tk.X)

# ==================== STATUS BAR ====================
status_label = tk.Label(
    root,
    text="Ready",
    font=("Arial", 9),
    bg="#cccccc",
    fg="black"
)
status_label.pack(side=tk.BOTTOM, fill=tk.X)

# ==================== MAIN LOOP ====================
if __name__ == "__main__":
    # Start the GUI
    root.mainloop()
