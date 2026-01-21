import argparse
from tqdm import tqdm
import torch
from torch.utils.data import TensorDataset, DataLoader
import mlflow
from models import build_model

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def read_data():
    #Read X_final, y_final to disk
    X_final = torch.load("./data/X_final.pt")
    y_final = torch.load("./data/y_final.pt")
    return X_final, y_final

def parse_args():
    parser = argparse.ArgumentParser(description="Train Hangman LSTM with Attention Model")
    parser.add_argument("--model_name", type=str, default="lstm_attn", help="Model name to use")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--embed_dim", type=int, default=32, help="Embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--input_vocab_size", type=int, default=27, help="Input vocabulary size") #26 alphabest + 1 for '_'
    parser.add_argument("--output_vocab_size", type=int, default=26, help="Output vocabulary size") #26 alphabest
    parser.add_argument("--train_size", type=int, default=3000000, help="Length of training data")
    return parser.parse_args()

def main():
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    mlflow.set_experiment("hangman_multilabel")
    with mlflow.start_run(run_name=f"{args.model_name}_eval"):
        mlflow.log_params(vars(args))

        X_final, y_final = read_data()
        model_name = args.model_name

        model = build_model(
            model_name=model_name,
            input_vocab_size=args.input_vocab_size,
            output_vocab_size=args.output_vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout
        ).to(device)

        model.load_state_dict(torch.load(f"./model/hangman_{model_name}.pth", map_location=device))

        # Validation
        start = args.train_size
        end = start + int(args.train_size * 0.2)
        X_test = X_final[start:end].to(device, dtype=torch.int32)
        y_test = y_final[start:end].to(device, dtype=torch.float32)

        test_dataset = TensorDataset(X_test, y_test)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

        criterion = torch.nn.BCEWithLogitsLoss()
        model.eval()
        total_loss = 0
        total_top1 = 0
        total_top3 = 0
        batch_count = 0

        with torch.inference_mode():
            for batch_idx, (batch_x, batch_y) in enumerate(tqdm(test_loader)):
                batch_x = batch_x.to(device, dtype=torch.int32)
                batch_y = batch_y.to(device, dtype=torch.float32)

                logits = model(batch_x)                  # (B, vocab_size)
                loss = criterion(logits, batch_y)        # BCEWithLogitsLoss
                total_loss += loss.item()

                # ---- Top-1 hit rate ----
                top1_idx = logits.argmax(dim=1)          # (B,)
                top1_hit = batch_y.gather(1, top1_idx.unsqueeze(1)).squeeze(1)
                total_top1 += (top1_hit > 0).float().mean().item()

                # ---- Top-3 hit rate ----
                top3_idx = logits.topk(3, dim=1).indices   # (B, 3)
                top3_hits = batch_y.gather(1, top3_idx).sum(dim=1)
                total_top3 += (top3_hits > 0).float().mean().item()

                batch_count += 1
                
                # Log metrics after each batch
                mlflow.log_metric("val_loss_batch", total_loss / batch_count, step=batch_idx)
                mlflow.log_metric("val_top1_hit_rate_batch", total_top1 / batch_count, step=batch_idx)
                mlflow.log_metric("val_top3_hit_rate_batch", total_top3 / batch_count, step=batch_idx)

        avg_loss = total_loss / len(test_loader)
        avg_top1 = total_top1 / len(test_loader)
        avg_top3 = total_top3 / len(test_loader)

        print(f"Validation loss: {avg_loss:.4f}")
        print(f"Validation Top-1 hit rate: {avg_top1:.4f}")
        print(f"Validation Top-3 hit rate: {avg_top3:.4f}")

if __name__ == "__main__":
    main()