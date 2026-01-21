import argparse
import torch
from torch.utils.data import TensorDataset, DataLoader
import tqdm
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
    parser.add_argument("--model_name", type=str, default="transformer", help="Model name to use")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2048, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--embed_dim", type=int, default=32, help="Embedding dimension")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden dimension")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of LSTM layers")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--input_vocab_size", type=int, default=28, help="Input vocabulary size") #26 alphabest + 1 for '_'
    parser.add_argument("--output_vocab_size", type=int, default=26, help="Output vocabulary size") #26 alphabest
    parser.add_argument("--train_size", type=int, default=3000000, help="Length of training data")

    return parser.parse_args()

def main():
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    # Setup MLflow experiment and run
    mlflow.set_experiment("hangman_multilabel")
    with mlflow.start_run(run_name=args.model_name):
        mlflow.log_params(vars(args))

        X_final, y_final = read_data()

        # Training setup - limiting to first 3 million samples for training
        train_size = args.train_size
        X_train = X_final[:train_size].to(device, dtype=torch.int32)
        y_train = y_final[:train_size].to(device, dtype=torch.float32)

        train_dataset = TensorDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

        model = build_model(model_name=args.model_name,
            input_vocab_size=args.input_vocab_size,
            output_vocab_size=args.output_vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout
        ).to(device)

        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        # Training loop
        for epoch in range(args.epochs):
            model.train()
            total_loss = 0
            for batch_x, batch_y in tqdm.tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1} - Loss: {avg_loss:.4f}")
            
            # Log metrics to MLflow
            mlflow.log_metric("loss", avg_loss, step=epoch)
        
        # Save model
        model_path = f"./model/hangman_{args.model_name}.pth"
        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(model_path, artifact_path="model")

        print("Training completed and model saved.")

if __name__ == "__main__":
    main()