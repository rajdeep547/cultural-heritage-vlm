import gradio as gr
from src.inference import CulturalHeritageDescriber
import os

# Load model
model_path = "outputs/merged_model"
if not os.path.exists(model_path):
    print("⚠️  Model not found! Please merge LoRA adapter first:")
    print("python src/merge_model.py --lora_path outputs/checkpoints/final_lora_adapter")
    exit(1)

describer = CulturalHeritageDescriber(model_path)

def describe_artifact(image, language, max_length):
    """Gradio interface for artifact description"""
    if image is None:
        return "Please upload an image"
    
    try:
        description = describer.describe(
            image_path=image,
            language=language,
            max_tokens=int(max_length)
        )
        return description
    except Exception as e:
        return f"Error: {str(e)}"

# Create Gradio interface
iface = gr.Interface(
    fn=describe_artifact,
    inputs=[
        gr.Image(type="filepath", label="Upload Cultural Heritage Image"),
        gr.Dropdown(
            choices=["en", "ko", "zh", "ja"],
            label="Language",
            value="en"
        ),
        gr.Slider(
            minimum=128,
            maximum=1024,
            value=512,
            step=64,
            label="Max Description Length"
        ),
    ],
    outputs=gr.Textbox(
        label="Museum-Grade Description",
        lines=15,
        max_lines=30
    ),
    title="🏛️ Cultural Heritage VLM - Museum-Grade Descriptions",
    description="""
    Upload an image of a cultural heritage artifact and get a museum-quality multilingual description.
    
    **Features:**
    - 🇺🇸 English, 🇰🇷 Korean, 🇨🇳 Chinese, 🇯🇵 Japanese support
    - Museum-grade descriptive language
    - Focus on visual elements, materials, and cultural significance
    - Accessible to general audiences
    """,
    examples=[
        ["data/images/artifact_001.jpg", "en", 512],
        ["data/images/artifact_002.jpg", "ko", 512],
    ],
    cache_examples=False,
    theme="default"
)

if __name__ == "__main__":
    print("\n🚀 Starting Cultural Heritage VLM Web Interface...")
    print("📍 Local URL: http://localhost:7860")
    print("📱 Share URL will be generated after launch\n")
    iface.launch(share=True)