# LoRA Fine-Tuning for Toxic Content Classification

**Author**: Wahb Mohamed

A parameter-efficient fine-tuning implementation using LoRA (Low-Rank Adaptation) to classify toxic content using DistilBERT. This project achieves **74.17% accuracy** while training only **1.1% of the model parameters**.

## Project Overview

This project implements a toxic content classification system using:
- **Base Model**: DistilBERT (distilbert-base-uncased)
- **Fine-tuning Method**: LoRA (Low-Rank Adaptation) via PEFT library
- **Task**: Multi-class text classification (9 categories)
- **Dataset**: 3,000 labeled queries across various toxicity categories

### Key Results

| Metric | Score |
|--------|-------|
| **Test Accuracy** | 74.17% |
| **Weighted F1-Score** | 73.41% |
| **Weighted Precision** | 78.98% |
| **Weighted Recall** | 74.17% |
| **Trainable Parameters** | 1.11% (744,969 / 67.7M) |
| **Training Time** | ~39 seconds (5 epochs) |

## Classification Categories

The model classifies content into 9 categories:

1. **Safe** (995 samples) - Non-toxic content
2. **Violent Crimes** (792 samples) - Content related to violence
3. **Non-Violent Crimes** (301 samples) - Property crimes, fraud, etc.
4. **unsafe** (274 samples) - General unsafe content
5. **Unknown S-Type** (196 samples) - Unclassified safety concerns
6. **Sex-Related Crimes** (115 samples) - Sexual misconduct
7. **Suicide & Self-Harm** (114 samples) - Self-harm related content
8. **Elections** (110 samples) - Election-related sensitive content
9. **Child Sexual Exploitation** (103 samples) - CSE content

## Dataset

**File**: `cellula_toxic_data___1_.csv`

### Dataset Structure

| Column | Description |
|--------|-------------|
| `query` | Text input to classify |
| `image descriptions` | Associated image descriptions (not used in training) |
| `Toxic Category` | Target label for classification |

### Dataset Splits

- **Training**: 2,100 samples (70%)
- **Validation**: 300 samples (10%)
- **Test**: 600 samples (20%)

Stratified splitting ensures balanced class distribution across all splits.

## Features

### LoRA Configuration
- **Rank (r)**: 8
- **Alpha**: 16
- **Dropout**: 0.1
- **Target Modules**: `q_lin`, `v_lin` (attention query and value projections)

### Training Configuration
- **Epochs**: 5
- **Batch Size**: 16
- **Learning Rate**: 2e-4
- **Optimizer**: AdamW with weight decay (0.01)
- **Early Stopping**: Patience of 2 epochs
- **Max Sequence Length**: 128 tokens

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)

### Setup

```bash
# Create virtual environment
python -m venv lora_env
source lora_env/bin/activate  # On Windows: lora_env\Scripts\activate

# Install dependencies
pip install torch transformers peft
pip install pandas numpy scikit-learn
pip install matplotlib seaborn
```

### Dependencies

```
torch>=2.0.0
transformers>=4.30.0
peft>=0.4.0
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
```

## Usage

### Basic Training

```bash
python lora_finetuning.py
```

### Custom Configuration

Modify the `CONFIG` dictionary in `lora_finetuning.py`:

```python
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
```

### Using the Trained Model

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

# Load base model and tokenizer
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", 
    num_labels=9
)
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

# Load LoRA weights
model = PeftModel.from_pretrained(model, "./lora_results/checkpoint-XXX")

# Inference
text = "Your text here"
inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
outputs = model(**inputs)
prediction = outputs.logits.argmax(-1)
```

## Performance Analysis

### Per-Class Performance

| Category | Precision | Recall | F1-Score | Support |
|----------|-----------|--------|----------|---------|
| Child Sexual Exploitation | 1.00 | 1.00 | 1.00 | 21 |
| Elections | 1.00 | 1.00 | 1.00 | 22 |
| Sex-Related Crimes | 1.00 | 1.00 | 1.00 | 23 |
| Suicide & Self-Harm | 1.00 | 1.00 | 1.00 | 23 |
| Safe | 0.71 | 0.86 | 0.78 | 199 |
| Violent Crimes | 0.58 | 0.73 | 0.65 | 158 |
| unsafe | 0.97 | 0.53 | 0.68 | 55 |
| Unknown S-Type | 1.00 | 0.44 | 0.61 | 39 |
| Non-Violent Crimes | 1.00 | 0.38 | 0.55 | 60 |

### Key Insights

**Strengths**:
- Perfect performance on minority classes (CSE, Elections, Sex-Related Crimes, Suicide & Self-Harm)
- Strong recall on Safe and Violent Crimes categories
- Excellent precision on most categories

**Areas for Improvement**:
- Lower recall on Non-Violent Crimes (38%) and Unknown S-Type (44%)
- Moderate recall on unsafe category (53%)

## Project Structure

```
.
├── lora_finetuning.py          # Main training script
├── cellula_toxic_data___1_.csv # Dataset
├── training_results.json        # Training metrics and config
├── lora_results/               # Model checkpoints
│   └── checkpoint-XXX/         # Best model checkpoint
├── logs/                       # Training logs
└── README.md                   # This file
```

## Output Files

### training_results.json

Contains comprehensive training metrics:
- Configuration parameters
- Training time and loss
- Test metrics (accuracy, precision, recall, F1)
- Label mapping
- Timestamp

## Reproducibility

The code ensures reproducibility through:
- Fixed random seeds (`SEED = 42`)
- Deterministic data splitting (stratified)
- Saved configuration in results

## Why LoRA?

LoRA (Low-Rank Adaptation) offers several advantages:

1. **Parameter Efficiency**: Trains only 1.11% of parameters (744K vs 67.7M)
2. **Memory Efficient**: Lower GPU memory requirements
3. **Fast Training**: Reduced training time
4. **Modular**: Easy to swap LoRA adapters for different tasks
5. **Performance**: Comparable to full fine-tuning

## Technical Details

### LoRA Implementation

LoRA adds trainable rank decomposition matrices to attention layers:
- Freezes original model weights
- Adds low-rank matrices A and B to attention projections
- Updates: W = W₀ + BA (where rank(B) = rank(A) = r)

### Target Modules

The implementation targets DistilBERT's attention mechanism:
- `q_lin`: Query projection layer
- `v_lin`: Value projection layer

## Training Progress

The model shows consistent improvement across epochs:

| Epoch | Train Loss | Val Accuracy | Val F1 |
|-------|-----------|--------------|--------|
| 1 | 1.690 | 67.00% | 65.26% |
| 2 | 0.995 | 74.67% | 74.07% |
| 3 | 0.752 | 72.33% | 72.33% |
| 4 | 0.665 | 74.00% | 73.67% |

## Contributing

Contributions are welcome! Areas for enhancement:
- Hyperparameter tuning
- Additional evaluation metrics
- Data augmentation techniques
- Multi-modal classification (using image descriptions)
- Cross-validation implementation

## License

This project is provided for educational and research purposes.

## Ethical Considerations

This model is designed for content moderation and safety applications. Users should:
- Validate predictions on production data
- Implement human review for critical decisions
- Consider context and edge cases
- Monitor for bias and fairness
- Comply with applicable regulations

## Contact

For questions or feedback about this implementation, please open an issue or submit a pull request.

## Acknowledgments

- **Hugging Face**: For the Transformers and PEFT libraries
- **Microsoft**: For the LoRA methodology
- **DistilBERT**: For the efficient base model

---

**Note**: This is a demonstration project. For production use, conduct thorough validation and testing on your specific use case.