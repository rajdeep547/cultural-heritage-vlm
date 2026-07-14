import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from datasets import load_metric
import json
from tqdm import tqdm
from PIL import Image
import argparse

def evaluate_model(model_path, test_data_path, metrics=["bleu", "rouge"]):
    """Evaluate fine-tuned model on test set"""
    
    print(f"Loading model from: {model_path}")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(model_path)
    
    # Load test data
    with open(test_data_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    
    # Load metrics
    bleu = load_metric("bleu") if "bleu" in metrics else None
    rouge = load_metric("rouge") if "rouge" in metrics else None
    
    predictions = []
    references = []
    
    # Evaluate each sample
    for item in tqdm(test_data, desc="Evaluating"):
        # Get ground truth
        for conv in item["conversations"]:
            if conv["from"] == "gpt":
                reference = conv["value"]
                references.append(reference)
                break
        
        # Get image
        image_path = f"data/images/{item['image']}"
        try:
            image = Image.open(image_path).convert("RGB")
        except:
            image = Image.new("RGB", (224, 224), color="white")
        
        # Generate prediction
        prompt = "Describe this artifact in museum-quality language."
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=256)
        
        prediction = processor.decode(outputs[0], skip_special_tokens=True)
        predictions.append(prediction)
    
    # Compute metrics
    results = {}
    if bleu:
        results["bleu"] = bleu.compute(predictions=predictions, references=references)
        print(f"BLEU Score: {results['bleu']}")
    if rouge:
        results["rouge"] = rouge.compute(predictions=predictions, references=references)
        print(f"ROUGE Score: {results['rouge']}")
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="outputs/merged_model")
    parser.add_argument("--test_data", type=str, default="data/processed/test_data.json")
    args = parser.parse_args()
    
    # Run evaluation
    results = evaluate_model(
        model_path=args.model_path,
        test_data_path=args.test_data
    )
    print("\n✅ Evaluation complete!")
    print("Results:", results)