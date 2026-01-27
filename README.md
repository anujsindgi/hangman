# Hangman Letter Predictor

A deep learning project that predicts the next best letter to guess in the Hangman word game using LSTM, Transformer, and CNN-GRU architectures with MLflow experiment tracking and API serving.

## Overview

This project trains neural networks to learn patterns in English words and predict which letters are most likely to appear given a partially revealed word pattern and game state (correct/wrong guesses). The model outputs probabilities for all 26 letters, enabling strategic letter selection in Hangman gameplay.

## Project Structure

```
.
├── dataset_creation.py      # Generate training data from word dictionary
├── train.py                 # Training pipeline with MLflow logging (chunked data)
├── eval.py                  # Evaluation pipeline with batch-level metrics (chunked data)
├── models.py                # LSTM, Transformer, and CNN-GRU-Attention architectures
├── inference.py             # Utility functions for encoding and inference
├── api.py                   # FastAPI server for model serving
├── ui.py                    # Streamlit UI for interactive predictions
├── data/
│   ├── words_250000_train.txt   # Dictionary of ~250k English words
│   └── chunks/                  # Chunked training data
│       ├── X_word_*.pt          # Encoded masked word patterns
│       ├── X_correct_*.pt       # Correct guessed letters (26-dim binary vectors)
│       ├── X_wrong_*.pt         # Wrong guessed letters (26-dim binary vectors)
│       └── y_final_*.pt         # Multi-label letter targets (26-dim binary vectors)
├── artifacts/
│   └── hangman_ckpt.pt          # Trained model checkpoint with config
└── __pycache__/
```

## Features

- **Multiple Model Architectures**:
  - **LSTM** (`lstm`): Bidirectional LSTM with embedding, masked mean pooling over sequence, conditioned on game state
  - **Transformer** (`transformer`): Transformer encoder with positional encoding, masked mean pooling, GELU activation, conditioned on game state
  - **CNN-GRU-Attention** (`cnn_gru_attn`): Parallel 1D convolutions (kernel sizes 3 & 5) → Bidirectional GRU → attention-based pooling, conditioned on game state

- **Game State Conditioning**: All models take as input:
  - Partially revealed word (masked with '\_' for unknown letters)
  - Vector of previously guessed correct letters (26-dim binary)
  - Vector of previously guessed wrong letters (26-dim binary)

- **MLflow Integration**: Comprehensive experiment tracking with:
  - Parameter logging (model hyperparameters)
  - Training metrics (loss per epoch)
  - Validation metrics (loss, top-1 & top-3 hit rates per batch)
  - Model artifact versioning

- **Multi-label Learning**: Models predict which letters can appear in a word (multi-hot binary classification)

- **API Serving**: FastAPI endpoint for model inference
- **Interactive UI**: Streamlit web interface for real-time predictions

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
pip install torch mlflow tqdm fastapi uvicorn streamlit requests
```

## Usage

### 1. Generate Dataset

```bash
python dataset_creation.py
```

Generates chunked training data files in `data/chunks/` from the word dictionary.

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

### 4. Run API Server

```bash
# Start FastAPI server on http://localhost:8000
uvicorn api:app --reload
```

API endpoints:

- `GET /health` - Health check
- `POST /predict` - Get top-k letter predictions

Example request:

```json
{
  "masked_word": "a__le",
  "top_k": 5,
  "banned_letters": []
}
```

### 5. Run Streamlit UI

```bash
# Start Streamlit app (requires API server running)
streamlit run ui.py
```

Open http://localhost:8501 in your browser for interactive predictions.

## Training Arguments

| Argument              | Type  | Default               | Description                                            |
| --------------------- | ----- | --------------------- | ------------------------------------------------------ |
| `--model_name`        | str   | `transformer`         | Model to use: `lstm`, `transformer`, or `cnn_gru_attn` |
| `--epochs`            | int   | 5                     | Number of training epochs                              |
| `--batch_size`        | int   | 2048                  | Batch size for training/evaluation                     |
| `--lr`                | float | 0.001                 | Learning rate                                          |
| `--embed_dim`         | int   | 64                    | Embedding dimension                                    |
| `--hidden_dim`        | int   | 128                   | Hidden dimension                                       |
| `--num_layers`        | int   | 2                     | Number of layers                                       |
| `--dropout`           | float | 0.3                   | Dropout rate                                           |
| `--input_vocab_size`  | int   | 28                    | Input vocab (PAD + '\_' + a-z = 28)                    |
| `--output_vocab_size` | int   | 26                    | Output vocab (a-z = 26)                                |
| `--chunks_dir`        | str   | `./data/chunks`       | Directory containing chunked training data             |
| `--max_chunks`        | int   | 60 (train) / 8 (eval) | Limit chunks used (debug). -1 = all                    |

## Evaluation Metrics

- **Loss**: Binary Cross-Entropy with Logits Loss
- **Top-1 Hit Rate**: Percentage of samples where the top-predicted letter is in the target set
- **Top-3 Hit Rate**: Percentage of samples where the top-3 predictions contain a target letter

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

### Chunked Data Files

Training data is stored in chunks for memory efficiency:

**X*word*\*.pt**

- Shape: `(N, seq_len)` where N is number of samples, seq_len=28
- Values: Integer-encoded characters (0=PAD, 1='\_', 2-27=a-z)
- Represents partially revealed words with '\_' for unknown letters

**X*correct*\*.pt**

- Shape: `(N, 26)`
- Values: Binary (0 or 1) for each letter a-z
- 1 indicates that letter has been correctly guessed

**X*wrong*\*.pt**

- Shape: `(N, 26)`
- Values: Binary (0 or 1) for each letter a-z
- 1 indicates that letter has been incorrectly guessed

**y*final*\*.pt**

- Shape: `(N, 26)`
- Values: Binary labels (0 or 1) for each letter a-z
- 1 indicates that letter appears in the word (target to predict)

## Model Architecture Details

### LSTM

- Embedding layer → Bidirectional LSTM → Masked mean pooling → Concatenate with game state vectors → FC layers with ReLU → Output
- Input: x_word (masked word), x_wrong (wrong guesses), x_correct (correct guesses)
- Game state vectors allow the model to adapt based on previous guesses

### Transformer

- Embedding layer → Positional encoding → Transformer encoder (configurable layers) → Masked mean pooling → Concatenate with game state vectors → FC layers with GELU → Output
- Supports: `nhead` (default 4), `dim_ff` (default 4×embed_dim), `max_len` (default 28) via kwargs

### CNN-GRU-Attention

- Embedding → Parallel 1D convolutions (kernel 3, 5) → Bidirectional GRU → Attention-weighted pooling → Concatenate with game state vectors → FC layers with ReLU → Output
- Uses masked attention to ignore padding tokens

## Example Workflow

```bash
# 1. Create dataset from word list
python dataset_creation.py

# 2. Train model with Transformer architecture
python train.py --model_name transformer --epochs 5

# 3. Evaluate the model
python eval.py --model_name transformer

# 4. Start API server
uvicorn api:app --reload

# 5. In a new terminal, start Streamlit UI
streamlit run ui.py

# 6. View results in MLflow UI (optional)
mlflow ui
```

Then:

- Open http://localhost:8501 to use the Streamlit UI
- Or send requests to http://localhost:8000/predict via the API
- Compare runs at http://localhost:5000 (MLflow)
