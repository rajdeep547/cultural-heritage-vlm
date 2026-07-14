import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import os
from transformers import AutoProcessor
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CulturalHeritageDataset(Dataset):
    """Custom dataset for cultural heritage image description"""
    
    def __init__(
        self,
        data_path: str,
        image_folder: str,
        processor: AutoProcessor,
        max_length: int = 2048,
        split: str = "train"
    ):
        self.data_path = data_path
        self.image_folder = image_folder
        self.processor = processor
        self.max_length = max_length
        self.split = split
        
        # Load data
        with open(data_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
            
        logger.info(f"Loaded {len(self.data)} samples from {split} set")
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load image
        image_path = os.path.join(self.image_folder, item["image"])
        try:
            image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            logger.warning(f"Image not found: {image_path}, using placeholder")
            image = Image.new("RGB", (224, 224), color="white")
            
        # Get conversation
        conversations = item["conversations"]
        
        # Extract human prompt and assistant response
        human_prompt = None
        assistant_response = None
        
        for conv in conversations:
            if conv["from"] == "human":
                human_prompt = conv["value"]
            elif conv["from"] == "gpt":
                assistant_response = conv["value"]
                
        # Prepare text input for Qwen2.5-VL
        if human_prompt and assistant_response:
            text = f"<|im_start|>user\n{human_prompt}<|im_end|>\n<|im_start|>assistant\n{assistant_response}<|im_end|>"
        else:
            text = f"Q: {human_prompt}\nA: {assistant_response}"
            
        # Process image and text
        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_length,
            truncation=True
        )
        
        # Remove batch dimension
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        
        # For language modeling, input_ids are labels
        inputs["labels"] = inputs["input_ids"].clone()
        
        return inputs

def create_data_collator():
    """Create data collator for batching"""
    def collate_fn(features):
        batch = {}
        for key in features[0].keys():
            if key in ["pixel_values"]:
                batch[key] = torch.stack([f[key] for f in features])
            else:
                batch[key] = torch.stack([f[key] for f in features])
        return batch
    return collate_fn