# Hangman Letter Predictor

A deep learning project that predicts the next best letter to guess in the Hangman word game using LSTM, Transformer, and CNN-GRU architectures with MLflow experiment tracking.

## Overview

This project trains neural networks to learn patterns in English words and predict which letters are most likely to appear given a partially revealed word pattern. The model outputs probabilities for all 26 letters, enabling strategic letter selection in Hangman gameplay.

## Project Structure

```
.
├── dataset_creation.py      # Generate training data from word dictionary
├── train.py                 # Training pipeline with MLflow logging
├── eval.py                  # Evaluation pipeline with batch-level metrics
├── models.py                # LSTM, Transformer, and CNN-GRU-Attention architectures
├── data/
│   ├── words_250000_train.txt   # Dictionary of ~250k English words
│   ├── X_final.pt               # Encoded word patterns (input features)
│   └── y_final.pt               # Multi-label letter targets
├── model/
│   └── hangman_lstm.pth         # Pre-trained model weights
└── __pycache__/
```

## Features

- **Multiple Model Architectures**:
  - **LSTM** (`lstm`): Bidirectional LSTM with embedding, mean pooling over sequence
  - **Transformer** (`transformer`): Transformer encoder with positional encoding, masked mean pooling, GELU activation
  - **CNN-GRU-Attention** (`cnn_gru_attn`): Parallel 1D convolutions (kernel sizes 3 & 5) → GRU → attention-based pooling

- **MLflow Integration**: Comprehensive experiment tracking with:
  - Parameter logging (model hyperparameters)
  - Training metrics (loss per epoch)
  - Validation metrics (loss, top-1 & top-3 hit rates per batch)
  - Model artifact versioning

- **Multi-label Learning**: Models predict which letters can appear in a word (not just binary classification)

## Setup

### Requirements

- Python 3.8+
- PyTorch
- MLflow
- tqdm

### Installation

```bash
# Clone/navigate to project directory
cd /path/to/Hangman

# Install dependencies
pip install torch mlflow tqdm
```

## Usage

### 1. Generate Dataset

```bash
python dataset_creation.py
```

Generates `X_final.pt` and `y_final.pt` from the word dictionary.

### 2. Train Model

```bash
# Train with default parameters
python train.py

# Train with custom hyperparameters
python train.py \
  --model_name transformer \
  --epochs 10 \
  --batch_size 512 \
  --lr 0.0005 \
  --embed_dim 64 \
  --hidden_dim 128 \
  --num_layers 2 \
  --dropout 0.3
```

### 3. Evaluate Model

```bash
# Evaluate with default parameters
python eval.py

# Evaluate specific model
python eval.py --model_name lstm
```

## Training Arguments

| Argument              | Type  | Default   | Description                                            |
| --------------------- | ----- | --------- | ------------------------------------------------------ |
| `--model_name`        | str   | `lstm`    | Model to use: `lstm`, `transformer`, or `cnn_gru_attn` |
| `--epochs`            | int   | 5         | Number of training epochs                              |
| `--batch_size`        | int   | 2048      | Batch size for training/evaluation                     |
| `--lr`                | float | 0.001     | Learning rate                                          |
| `--embed_dim`         | int   | 32        | Embedding dimension                                    |
| `--hidden_dim`        | int   | 64        | LSTM hidden dimension                                  |
| `--num_layers`        | int   | 2         | Number of LSTM layers                                  |
| `--dropout`           | float | 0.3       | Dropout rate                                           |
| `--input_vocab_size`  | int   | 27        | Input vocab (26 letters + 1 for '\_')                  |
| `--output_vocab_size` | int   | 26        | Output vocab (26 letters)                              |
| `--train_size`        | int   | 3,000,000 | Number of training samples                             |

## Evaluation Metrics

- **Loss**: Binary Cross-Entropy with Logits Loss
- **Top-1 Hit Rate**: Percentage of words where the top-predicted letter is correct
- **Top-3 Hit Rate**: Percentage of words where the top-3 predictions contain a correct letter

## MLflow Tracking

Monitor experiments via MLflow UI:

```bash
mlflow ui
```

Then open http://localhost:5000 to view:

- Training runs with loss curves
- Evaluation runs with validation metrics
- Model parameter comparisons
- Saved model artifacts

## Data Format

### Input (X_final.pt)

- Shape: `(N, seq_len)` where N is number of samples
- Values: Integer-encoded characters (0=padding, 1-26=letters, 27='\_')
- Represents partially revealed words with '\_' for unknown letters

### Output (y_final.pt)

- Shape: `(N, 26)`
- Values: Binary labels (0 or 1) for each letter a-z
- 1 indicates that letter appears in the word

## Model Architecture Details

### LSTM

- Embedding layer → Bidirectional LSTM → Mean pooling over sequence → Fully connected output
- Does not use `num_layers` parameter (single layer used)

### Transformer

- Embedding layer → Positional encoding → Transformer encoder (configurable layers) → Masked mean pooling → FC layers with GELU activation
- Supports: `nhead` (default 4), `dim_ff` (default 4×embed_dim), `max_len` (default 28) via kwargs

### CNN-GRU-Attention

- Embedding → Parallel 1D convolutions (kernel 3, 5) → Bidirectional GRU → Attention weights → Context pooling → FC layers with ReLU activation
- Uses masked attention to ignore padding tokens

## Model Performance

Current best model architectures:

- LSTM: Fast inference, good baseline
- Transformer: Parallelizable, captures long-range dependencies, masked attention handles padding
- CNN-GRU-Attention: Hybrid approach combining local pattern detection with sequential modeling

## Example Workflow

```bash
# 1. Create dataset from word list
python dataset_creation.py

# 2. Train models with different architectures
python train.py --model_name lstm --epochs 5
python train.py --model_name transformer --epochs 5
python train.py --model_name cnn_gru_attn --epochs 5

# 3. Evaluate each model
python eval.py --model_name lstm
python eval.py --model_name transformer
python eval.py --model_name cnn_gru_attn

# 4. Compare results in MLflow UI
mlflow ui
```

## Notes

- Training uses first 3M samples; validation uses next 20% of data
- Models are saved in `./model/` directory
- MLflow experiment data stored in `./mlruns/`
- GPU support via Apple MPS, CUDA, or CPU fallback

## Future Improvements

- Add more sophisticated attention mechanisms
- Implement curriculum learning
- Add character-level bidirectional modeling
- Experiment with contrastive learning approaches
- Deploy as REST API for interactive Hangman solver
