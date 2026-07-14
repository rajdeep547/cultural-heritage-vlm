import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
import os

def merge_lora_adapter(
    base_model_id: str,
    lora_path: str,
    output_path: str
):
    """Merge LoRA weights into base model"""
    
    print(f"Loading base model: {base_model_id}")
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    print(f"Loading LoRA adapter: {lora_path}")
    model = PeftModel.from_pretrained(base_model, lora_path)
    
    print("Merging weights...")
    merged_model = model.merge_and_unload()
    
    print(f"Saving merged model to: {output_path}")
    merged_model.save_pretrained(output_path)
    
    processor = AutoProcessor.from_pretrained(base_model_id)
    processor.save_pretrained(output_path)
    
    print("✅ Model merged successfully!")
    return merged_model

def load_model(model_path: str):
    """Load a fine-tuned or merged model"""
    print(f"Loading model from: {model_path}")
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    
    processor = AutoProcessor.from_pretrained(model_path)
    
    return model, processor