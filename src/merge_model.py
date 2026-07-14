import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
import os
import argparse

def merge_lora_adapter(
    base_model_id: str,
    lora_path: str,
    output_path: str
):
    """Merge LoRA weights into base model"""
    
    print("=" * 60)
    print("🔄 Merging LoRA Adapter with Base Model")
    print("=" * 60)
    
    if not os.path.exists(lora_path):
        print(f"❌ LoRA path not found: {lora_path}")
        return False
    
    print(f"\n📂 Base Model: {base_model_id}")
    print(f"📂 LoRA Path: {lora_path}")
    print(f"📂 Output Path: {output_path}")
    
    try:
        print("\n⏳ Loading base model...")
        base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            base_model_id,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
        )
        print("✅ Base model loaded")
        
        print("\n⏳ Loading LoRA adapter...")
        model = PeftModel.from_pretrained(base_model, lora_path)
        print("✅ LoRA adapter loaded")
        
        print("\n⏳ Merging weights...")
        merged_model = model.merge_and_unload()
        print("✅ Weights merged")
        
        os.makedirs(output_path, exist_ok=True)
        
        print(f"\n⏳ Saving merged model to: {output_path}")
        merged_model.save_pretrained(output_path)
        print("✅ Model saved")
        
        print("\n⏳ Saving processor...")
        processor = AutoProcessor.from_pretrained(base_model_id, trust_remote_code=True)
        processor.save_pretrained(output_path)
        print("✅ Processor saved")
        
        print("\n" + "=" * 60)
        print("✅ Model merged successfully!")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"\n❌ Error during merging: {e}")
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="outputs/merged_model")
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen2-VL-2B-Instruct")
    args = parser.parse_args()
    
    merge_lora_adapter(
        base_model_id=args.base_model,
        lora_path=args.lora_path,
        output_path=args.output_path
    )