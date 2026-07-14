import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import argparse
import os
import logging
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CulturalHeritageDescriber:
    def __init__(self, model_path: str):
        logger.info(f"Loading model from: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        logger.info("✅ Model loaded successfully")
    
    def describe(self, image_path: str, language: str = "en", max_tokens: int = 256):
        """Generate museum-grade description"""
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # Load image
        image = Image.open(image_path).convert("RGB")
        logger.info(f"📷 Image loaded: {image.size}")
        
        # Image token for Qwen2-VL
        image_token = "<|vision_start|><|image_pad|><|vision_end|>"
        
        # Prompts
        prompts = {
            "en": "Describe this cultural heritage artifact in museum-quality English. Focus on visual elements, materials, craftsmanship, and cultural significance.",
            "ko": "이 문화유산을 한국어로 박물관 수준으로 설명해주세요.",
            "zh": "用博物馆级别的语言描述这个文化遗产。",
            "ja": "この文化遺産を美術館品質の日本語で説明してください。",
        }
        
        user_prompt = prompts.get(language, prompts["en"])
        
        # CRITICAL FIX: Use the correct Qwen2-VL chat format
        # The conversation must be formatted as a list of messages
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_prompt}
                ]
            }
        ]
        
        # Apply the chat template - this is what converts to the right format
        try:
            text = self.processor.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=True
            )
            logger.info(f"✅ Chat template applied successfully")
            logger.info(f"📝 Formatted: {text[:150]}...")
        except Exception as e:
            logger.warning(f"Chat template failed: {e}")
            # Manual fallback
            text = f"<|im_start|>user\n{image_token}{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
        
        # Process inputs
        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
        )
        
        # Generate
        logger.info("⏳ Generating description...")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.05,
                pad_token_id=self.processor.tokenizer.eos_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
            )
        
        # Decode
        description = self.processor.decode(
            outputs[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        
        # Extract just the assistant's response
        # Look for the assistant turn
        if "<|im_start|>assistant" in description:
            parts = description.split("<|im_start|>assistant")
            if len(parts) > 1:
                description = parts[-1].strip()
        elif "assistant" in description.lower():
            parts = description.lower().split("assistant")
            if len(parts) > 1:
                description = parts[-1].strip()
        
        # Remove the user prompt if it's still there
        for prompt in prompts.values():
            if prompt in description:
                description = description.replace(prompt, "").strip()
        
        # Clean up special tokens
        description = description.replace("<|im_start|>", "")
        description = description.replace("<|im_end|>", "")
        description = description.replace("<|vision_start|>", "")
        description = description.replace("<|vision_end|>", "")
        description = description.replace("<|image_pad|>", "")
        
        # Remove any "user:" or "User:" prefixes
        description = re.sub(r'^(user|User|USER)\s*[:：]\s*', '', description)
        
        # Remove any remaining prompt fragments
        description = re.sub(r'^Describe this cultural heritage artifact.*?\.\s*', '', description)
        description = re.sub(r'^이 문화유산을 한국어로.*?\.\s*', '', description)
        description = re.sub(r'^用博物馆级别的语言描述.*?\.\s*', '', description)
        description = re.sub(r'^この文化遺産を美術館品質の日本語で.*?\.\s*', '', description)
        
        description = description.strip()
        
        if not description:
            logger.warning("⚠️ Empty description, trying alternative approach...")
            return self._fallback_generation(image, user_prompt, max_tokens)
        
        logger.info(f"✅ Description generated ({len(description)} chars)")
        return description
    
    def _fallback_generation(self, image, prompt, max_tokens):
        """Fallback: Use the model directly without chat template"""
        try:
            # Use the simplest format possible
            image_token = "<|vision_start|><|image_pad|><|vision_end|>"
            text = f"{image_token}Describe this artifact:"
            
            inputs = self.processor(
                text=text,
                images=image,
                return_tensors="pt",
            )
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                )
            
            description = self.processor.decode(
                outputs[0],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            
            # Remove the prompt
            description = description.replace(text, "").strip()
            description = description.replace("Describe this artifact:", "").strip()
            
            return description or "No description generated. Please try again with a different prompt."
        except Exception as e:
            return f"Error: {str(e)}"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--language", type=str, default="en", choices=["en", "ko", "zh", "ja"])
    parser.add_argument("--max_tokens", type=int, default=256)
    args = parser.parse_args()
    
    try:
        describer = CulturalHeritageDescriber(args.model_path)
        
        print("\n" + "=" * 70)
        print(f"🖼️  Describing: {args.image_path}")
        print(f"🌐 Language: {args.language}")
        print("=" * 70)
        print()
        
        description = describer.describe(
            args.image_path,
            language=args.language,
            max_tokens=args.max_tokens
        )
        
        print(description)
        print("\n" + "=" * 70)
        print("✅ Done!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()