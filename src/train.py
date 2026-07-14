import torch
import yaml
import argparse
import os
import logging
import sys

# Add path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import (
    Qwen2VLForConditionalGeneration,
    AutoProcessor,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

# Try importing data_utils
try:
    from data_utils import CulturalHeritageDataset, create_data_collator
except ImportError:
    print("⚠️  data_utils not found. Make sure it exists in src/")
    sys.exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_config(config_path):
    """Load YAML configuration"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def setup_model_and_processor(config):
    """Setup base model with QLoRA quantization"""
    
    # Quantization config for QLoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.get("bits", 4) == 4,
        bnb_4bit_quant_type=config.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=torch.bfloat16 if config.get("bnb_4bit_compute_dtype") == "bfloat16" else torch.float16,
        bnb_4bit_use_double_quant=config.get("bnb_4bit_use_double_quant", True),
    )
    
    # Load model
    logger.info(f"Loading model: {config['model_id']}")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        config["model_id"],
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    
    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=config.get("lora_rank", 8),
        lora_alpha=config.get("lora_alpha", 32),
        target_modules=config.get("lora_target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]),
        lora_dropout=config.get("lora_dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load processor
    processor = AutoProcessor.from_pretrained(config["model_id"])
    
    return model, processor

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--resume_from", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup model and processor
    model, processor = setup_model_and_processor(config)
    
    # Setup dataset
    dataset = CulturalHeritageDataset(
        data_path=config["data_path"],
        image_folder=config.get("image_folder", "data/images/"),
        processor=processor,
        max_length=config.get("max_length", 2048),
    )
    
    # Split dataset
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    
    # Training arguments - FIXED: evaluation_strategy -> eval_strategy
    training_args = TrainingArguments(
        output_dir=config.get("output_dir", "outputs/checkpoints"),
        num_train_epochs=config.get("num_train_epochs", 3),
        per_device_train_batch_size=config.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=config.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=config.get("gradient_accumulation_steps", 8),
        learning_rate=config.get("learning_rate", 1e-4),
        warmup_steps=config.get("warmup_steps", 100),
        weight_decay=config.get("weight_decay", 0.01),
        logging_steps=config.get("logging_steps", 10),
        save_steps=config.get("save_steps", 100),
        eval_steps=config.get("eval_steps", 100),
        eval_strategy="steps",  # FIXED: was 'evaluation_strategy'
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=config.get("fp16", False),
        bf16=config.get("bf16", True),
        dataloader_pin_memory=False,
        report_to=config.get("report_to", "tensorboard"),
        gradient_checkpointing=config.get("gradient_checkpointing", True),
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )
    
    # Data collator
    data_collator = create_data_collator()
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    
    # Start training
    logger.info("Starting training...")
    if args.resume_from:
        trainer.train(resume_from_checkpoint=args.resume_from)
    else:
        trainer.train()
    
    # Save final model
    logger.info("Saving final model...")
    model.save_pretrained(os.path.join(config["output_dir"], "final_lora_adapter"))
    
    logger.info("✅ Training complete!")

if __name__ == "__main__":
    main()