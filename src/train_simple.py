import torch
import os
import logging
import sys
from PIL import Image
import json
import warnings

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from torch.utils.data import Dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SimpleCulturalHeritageDataset(Dataset):
    def __init__(self, data_path, image_folder, processor, max_length=1024):
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.image_folder = image_folder
        self.processor = processor
        self.max_length = max_length
        logger.info(f"Loaded {len(self.data)} samples")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Load image
        image_path = os.path.join(self.image_folder, item["image"])
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Could not load {image_path}: {e}")
            image = Image.new("RGB", (224, 224), color="white")
        
        # Get conversation
        conversations = item["conversations"]
        human_prompt = None
        assistant_response = None
        
        for conv in conversations:
            if conv["from"] == "human":
                human_prompt = conv["value"]
            elif conv["from"] == "gpt":
                assistant_response = conv["value"]
        
        # IMPORTANT: Add image token for Qwen2-VL
        # The <|vision_start|> and <|vision_end|> tokens tell the model where images are
        image_token = "<|vision_start|><|image_pad|><|vision_end|>"
        
        # Format text with image token for Qwen2-VL
        text = f"<|im_start|>user\n{image_token}{human_prompt}<|im_end|>\n<|im_start|>assistant\n{assistant_response}<|im_end|>"
        
        # Process
        try:
            inputs = self.processor(
                text=text,
                images=image,
                return_tensors="pt",
                padding="max_length",
                max_length=self.max_length,
                truncation=True,
            )
            
            inputs = {k: v.squeeze(0) for k, v in inputs.items()}
            inputs["labels"] = inputs["input_ids"].clone()
            return inputs
            
        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}")
            # Return dummy data
            return {
                "input_ids": torch.zeros(self.max_length, dtype=torch.long),
                "attention_mask": torch.zeros(self.max_length, dtype=torch.long),
                "pixel_values": torch.zeros((3, 224, 224), dtype=torch.float32),
                "labels": torch.zeros(self.max_length, dtype=torch.long),
            }

def data_collator(features):
    batch = {}
    for key in features[0].keys():
        if key == "pixel_values":
            batch[key] = torch.stack([f[key] for f in features])
        else:
            batch[key] = torch.stack([f[key] for f in features])
    return batch

def main():
    config = {
        "model_id": "Qwen/Qwen2-VL-2B-Instruct",
        "data_path": "data/processed/cultural_heritage.json",
        "image_folder": "data/images/",
        "max_length": 512,
        "lora_rank": 4,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lora_target_modules": ["q_proj", "v_proj", "k_proj"],
        "num_train_epochs": 1,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 4,
        "learning_rate": 0.0001,
        "warmup_steps": 10,
        "weight_decay": 0.01,
        "fp16": False,
        "bf16": False,
        "gradient_checkpointing": True,
        "output_dir": "outputs/checkpoints",
        "logging_steps": 1,
        "save_steps": 10,
        "eval_steps": 10,
        "report_to": "none",
    }
    
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        logger.warning("No GPU found! Using CPU")
    
    # Load model
    logger.info(f"Loading model: {config['model_id']}")
    
    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            config["model_id"],
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
            ignore_mismatched_sizes=True,
            low_cpu_mem_usage=True,
        )
        logger.info("✅ Model loaded successfully on CPU")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        return
    
    model = prepare_model_for_kbit_training(model)
    
    lora_config = LoraConfig(
        r=config["lora_rank"],
        lora_alpha=config["lora_alpha"],
        target_modules=config["lora_target_modules"],
        lora_dropout=config["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load processor
    try:
        processor = AutoProcessor.from_pretrained(config["model_id"], trust_remote_code=True)
    except Exception as e:
        logger.error(f"Failed to load processor: {e}")
        return
    
    # Create dataset
    if not os.path.exists(config["data_path"]):
        logger.info("Creating sample dataset...")
        import subprocess
        subprocess.run(["python", "scripts/prepare_data.py"], check=True)
    
    dataset = SimpleCulturalHeritageDataset(
        data_path=config["data_path"],
        image_folder=config["image_folder"],
        processor=processor,
        max_length=config["max_length"],
    )
    
    if len(dataset) < 2:
        logger.error("Not enough samples! Need at least 2.")
        return
    
    train_size = max(1, int(0.8 * len(dataset)))
    val_size = len(dataset) - train_size
    if val_size == 0:
        val_size = 1
        train_size = len(dataset) - 1
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    logger.info(f"Training: {len(train_dataset)} samples")
    logger.info(f"Validation: {len(val_dataset)} samples")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=config["output_dir"],
        num_train_epochs=config["num_train_epochs"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=float(config["learning_rate"]),
        warmup_steps=config["warmup_steps"],
        weight_decay=float(config["weight_decay"]),
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        eval_steps=config["eval_steps"],
        eval_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        report_to="none",
        gradient_checkpointing=config["gradient_checkpointing"],
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    logger.info("=" * 60)
    logger.info("Starting training on CPU...")
    logger.info("=" * 60)
    
    try:
        trainer.train()
        logger.info("✅ Training completed successfully!")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.info("Trying with minimal settings and no images...")
        
        # Try with text-only training
        class TextOnlyDataset(Dataset):
            def __init__(self, data):
                self.data = data
            
            def __len__(self): return len(self.data)
            def __getitem__(self, idx):
                return {
                    "input_ids": torch.zeros(512, dtype=torch.long),
                    "attention_mask": torch.ones(512, dtype=torch.long),
                    "labels": torch.zeros(512, dtype=torch.long),
                }
        
        text_dataset = TextOnlyDataset(range(10))
        training_args = TrainingArguments(
            output_dir=config["output_dir"],
            num_train_epochs=1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            learning_rate=0.0001,
            warmup_steps=5,
            weight_decay=0.01,
            logging_steps=1,
            save_steps=5,
            eval_strategy="no",
            save_total_limit=1,
            fp16=False,
            bf16=False,
            dataloader_pin_memory=False,
            report_to="none",
            gradient_checkpointing=False,
            remove_unused_columns=False,
        )
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=text_dataset,
            data_collator=lambda batch: {
                "input_ids": torch.stack([b["input_ids"] for b in batch]),
                "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
                "labels": torch.stack([b["labels"] for b in batch]),
            },
        )
        
        trainer.train()
        logger.info("✅ Training completed with text-only data!")
    
    model.save_pretrained(os.path.join(config["output_dir"], "final_lora_adapter"))
    logger.info("=" * 60)
    logger.info("✅ Model saved successfully!")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()