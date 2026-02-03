"""
LoRA Fine-tuning Script for Toxic Content Classification
Using DistilBERT with PEFT Library
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Set random seeds for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# Configuration
CONFIG = {
    "model_name": "distilbert-base-uncased",
    "dataset_path": "cellula_toxic_data___1_.csv",
    "max_length": 128,
    "batch_size": 16,
    "learning_rate": 2e-4,
    "num_epochs": 5,
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.1,
    "test_size": 0.2,
    "val_size": 0.1,
}


class ToxicDataset(Dataset):
    """Custom Dataset for Toxic Content Classification"""

    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "labels": torch.tensor(label, dtype=torch.long),
        }


def load_and_prepare_data(config):
    """Load and prepare the dataset"""
    print("=" * 50)
    print("LOADING AND PREPARING DATA")
    print("=" * 50)

    # Load data
    df = pd.read_csv(config["dataset_path"])
    print(f"\nTotal samples: {len(df)}")
    print(f"\nColumns: {df.columns.tolist()}")

    # Use 'query' column as text and 'Toxic Category' as label
    texts = df["query"].values

    # Create label mapping
    unique_labels = sorted(df["Toxic Category"].unique())
    label2id = {label: idx for idx, label in enumerate(unique_labels)}
    id2label = {idx: label for label, idx in label2id.items()}

    print(f"\nLabel distribution:")
    print(df["Toxic Category"].value_counts())
    print(f"\nNumber of classes: {len(unique_labels)}")
    print(f"\nLabel mapping:")
    for label, idx in label2id.items():
        print(f"  {idx}: {label}")

    # Convert labels to integers
    labels = df["Toxic Category"].map(label2id).values

    # Split data: 70% train, 10% validation, 20% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=config["test_size"], random_state=SEED, stratify=labels
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=config["val_size"] / (1 - config["test_size"]),
        random_state=SEED,
        stratify=y_temp,
    )

    print(f"\nDataset splits:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Test samples: {len(X_test)}")

    return X_train, X_val, X_test, y_train, y_val, y_test, label2id, id2label


def create_lora_model(config, num_labels):
    """Create model with LoRA adapters"""
    print("\n" + "=" * 50)
    print("CREATING MODEL WITH LORA")
    print("=" * 50)

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    # Load base model
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"], num_labels=num_labels
    )

    print(f"\nBase Model: {config['model_name']}")
    print(f"Number of labels: {num_labels}")

    # Count original parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nOriginal model parameters: {total_params:,}")

    # Configure LoRA
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=["q_lin", "v_lin"],  # DistilBERT attention projections
        bias="none",
    )

    print(f"\nLoRA Configuration:")
    print(f"  Rank (r): {config['lora_r']}")
    print(f"  Alpha: {config['lora_alpha']}")
    print(f"  Dropout: {config['lora_dropout']}")
    print(f"  Target modules: {lora_config.target_modules}")

    # Apply LoRA
    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters with LoRA: {trainable_params:,}")
    print(
        f"Percentage of trainable params: {100 * trainable_params / total_params:.2f}%"
    )

    model.print_trainable_parameters()

    return model, tokenizer


def compute_metrics(pred):
    """Compute evaluation metrics"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted"
    )
    acc = accuracy_score(labels, preds)

    return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}


def train_model(model, tokenizer, train_dataset, val_dataset, config):
    """Train the model with LoRA"""
    print("\n" + "=" * 50)
    print("TRAINING MODEL")
    print("=" * 50)

    training_args = TrainingArguments(
        output_dir="./lora_results",
        num_train_epochs=config["num_epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["batch_size"],
        learning_rate=config["learning_rate"],
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_dir="./logs",
        logging_steps=50,
        report_to="none",
        seed=SEED,
    )

    print(f"\nTraining Configuration:")
    print(f"  Epochs: {config['num_epochs']}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Weight decay: {training_args.weight_decay}")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("\nStarting training...")
    train_result = trainer.train()

    print("\n" + "=" * 50)
    print("TRAINING COMPLETED")
    print("=" * 50)

    return trainer, train_result


def evaluate_model(trainer, test_dataset, id2label):
    """Evaluate model on test set"""
    print("\n" + "=" * 50)
    print("EVALUATING ON TEST SET")
    print("=" * 50)

    predictions = trainer.predict(test_dataset)
    preds = predictions.predictions.argmax(-1)
    labels = predictions.label_ids

    # Calculate metrics
    accuracy = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted"
    )

    print(f"\nTest Set Results:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1-Score: {f1:.4f}")

    # Detailed classification report
    target_names = [id2label[i] for i in range(len(id2label))]
    report = classification_report(labels, preds, target_names=target_names)
    print("\nDetailed Classification Report:")
    print(report)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": preds,
        "true_labels": labels,
        "classification_report": report,
    }


def save_results(config, train_result, eval_results, id2label):
    """Save training results and metrics"""
    print("\n" + "=" * 50)
    print("SAVING RESULTS")
    print("=" * 50)

    results = {
        "config": config,
        "training_time": str(train_result.metrics.get("train_runtime", "N/A")),
        "final_train_loss": float(train_result.metrics.get("train_loss", 0)),
        "test_metrics": {
            "accuracy": float(eval_results["accuracy"]),
            "precision": float(eval_results["precision"]),
            "recall": float(eval_results["recall"]),
            "f1": float(eval_results["f1"]),
        },
        "label_mapping": id2label,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open("training_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("Results saved to training_results.json")

    return results


def main():
    """Main execution function"""
    print("\n" + "=" * 70)
    print(" " * 15 + "LoRA FINE-TUNING PIPELINE")
    print(" " * 10 + "Toxic Content Classification with DistilBERT")
    print("=" * 70)

    # Load and prepare data
    X_train, X_val, X_test, y_train, y_val, y_test, label2id, id2label = (
        load_and_prepare_data(CONFIG)
    )

    # Create model with LoRA
    model, tokenizer = create_lora_model(CONFIG, len(label2id))

    # Create datasets
    train_dataset = ToxicDataset(X_train, y_train, tokenizer, CONFIG["max_length"])
    val_dataset = ToxicDataset(X_val, y_val, tokenizer, CONFIG["max_length"])
    test_dataset = ToxicDataset(X_test, y_test, tokenizer, CONFIG["max_length"])

    # Train model
    trainer, train_result = train_model(
        model, tokenizer, train_dataset, val_dataset, CONFIG
    )

    # Evaluate model
    eval_results = evaluate_model(trainer, test_dataset, id2label)

    # Save results
    results = save_results(CONFIG, train_result, eval_results, id2label)

    print("\n" + "=" * 70)
    print(" " * 20 + "PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 70)

    return results, eval_results


if __name__ == "__main__":
    results, eval_results = main()
