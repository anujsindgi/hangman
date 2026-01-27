import argparse
import glob
import os
import tqdm
import torch
from torch.utils.data import TensorDataset, DataLoader
import mlflow

from models import build_model


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Hangman Model (chunked)")

    parser.add_argument("--model_name", type=str, default="transformer")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--input_vocab_size", type=int, default=28)   # PAD + '_' + a-z
    parser.add_argument("--output_vocab_size", type=int, default=26)  # a-z only

    parser.add_argument("--chunks_dir", type=str, default="./data/chunks")
    parser.add_argument("--max_chunks", type=int, default=60, help="Limit chunks used (debug). -1 = all")

    return parser.parse_args()


def list_chunk_ids(chunks_dir):
    paths = sorted(glob.glob(os.path.join(chunks_dir, "X_word_*.pt")))
    chunk_ids = [os.path.basename(p).split("_")[-1].split(".")[0] for p in paths]
    return chunk_ids


def load_chunk(chunks_dir, cid):
    X_word = torch.load(os.path.join(chunks_dir, f"X_word_{cid}.pt"), map_location="cpu")
    X_correct = torch.load(os.path.join(chunks_dir, f"X_correct_{cid}.pt"), map_location="cpu")
    X_wrong = torch.load(os.path.join(chunks_dir, f"X_wrong_{cid}.pt"), map_location="cpu")
    y_final = torch.load(os.path.join(chunks_dir, f"y_final_{cid}.pt"), map_location="cpu")
    return X_word, X_correct, X_wrong, y_final


def main():
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    # ---- MLflow ----
    mlflow.set_experiment("hangman_multilabel_chunked")

    with mlflow.start_run(run_name=args.model_name):
        mlflow.log_params(vars(args))

        # ---- Build model once ----
        model = build_model(
            model_name=args.model_name,
            input_vocab_size=args.input_vocab_size,
            output_vocab_size=args.output_vocab_size,
            embed_dim=args.embed_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout
        ).to(device)

        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

        chunk_ids = list_chunk_ids(args.chunks_dir)
        if len(chunk_ids) == 0:
            raise FileNotFoundError(f"No chunk files found in {args.chunks_dir}")

        if args.max_chunks != -1:
            chunk_ids = chunk_ids[:args.max_chunks]

        print(f"Found {len(chunk_ids)} chunks")

        global_step = 0

        # ---- Train ----
        for epoch in range(args.epochs):
            model.train()
            epoch_loss_sum = 0.0
            epoch_batches = 0

            for cid in tqdm.tqdm(chunk_ids, desc=f"Epoch {epoch+1}/{args.epochs} - chunks"):
                X_word, X_correct, X_wrong, y_final = load_chunk(args.chunks_dir, cid)

                # Dataset + Loader (keep num_workers=0 on Mac)
                ds = TensorDataset(X_word, X_correct, X_wrong, y_final)
                loader = DataLoader(
                    ds,
                    batch_size=args.batch_size,
                    shuffle=True,
                    num_workers=0
                )

                for batch_word, batch_correct, batch_wrong, batch_y in loader:
                    batch_word = batch_word.to(device).int()          # embedding indices
                    batch_correct = batch_correct.to(device).float()
                    batch_wrong = batch_wrong.to(device).float()
                    batch_y = batch_y.to(device).float()

                    optimizer.zero_grad()

                    # your model must support these inputs
                    logits = model(batch_word, batch_wrong, batch_correct)

                    loss = criterion(logits, batch_y)
                    loss.backward()
                    optimizer.step()

                    epoch_loss_sum += loss.item()
                    epoch_batches += 1

                    # optional: log batch loss sometimes
                    if global_step % 200 == 0:
                        mlflow.log_metric("batch_loss", loss.item(), step=global_step)

                    global_step += 1

            avg_epoch_loss = epoch_loss_sum / max(epoch_batches, 1)
            print(f"Epoch {epoch+1} - Train Loss: {avg_epoch_loss:.4f}")

            mlflow.log_metric("train_loss", avg_epoch_loss, step=epoch)

        # ---- Save checkpoint ----
        os.makedirs("./artifacts", exist_ok=True)

        ckpt = {
            "model_name": args.model_name,
            "model_state": model.state_dict(),
            "config": vars(args),
        }

        ckpt_path = "./artifacts/hangman_ckpt.pt"
        torch.save(ckpt, ckpt_path)

        mlflow.log_artifact(ckpt_path, artifact_path="checkpoints")

        print("Training complete. Saved:", ckpt_path)


if __name__ == "__main__":
    main()