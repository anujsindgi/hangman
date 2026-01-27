import argparse
import glob
import os
from tqdm import tqdm
import torch
from torch.utils.data import TensorDataset, DataLoader
import mlflow

from models import build_model


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Hangman model (chunked)")

    parser.add_argument("--model_name", type=str, default="transformer")
    parser.add_argument("--batch_size", type=int, default=2048)

    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)

    parser.add_argument("--input_vocab_size", type=int, default=28)
    parser.add_argument("--output_vocab_size", type=int, default=26)

    parser.add_argument("--chunks_dir", type=str, default="./data/chunks")
    parser.add_argument("--ckpt_path", type=str, default="./artifacts/hangman_ckpt.pt")

    parser.add_argument("--max_chunks", type=int, default=8, help="Limit chunks used (debug). -1 = all")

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


def topk_hit_rate(logits, y_true, k=3):
    """
    logits: (B, 26)
    y_true: (B, 26) multi-hot float
    """
    topk_idx = logits.topk(k, dim=1).indices
    hits = y_true.gather(1, topk_idx).sum(dim=1)
    return (hits > 0).float().mean().item()


def main():
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    # ---- MLflow ----
    mlflow.set_experiment("hangman_multilabel_chunked")
    with mlflow.start_run(run_name=f"{args.model_name}_eval"):
        mlflow.log_params(vars(args))

        # ---- Load checkpoint ----
        ckpt = torch.load(args.ckpt_path, map_location=device)

        model = build_model(
            model_name=ckpt["model_name"],  # use saved model name
            input_vocab_size=args.input_vocab_size,
            output_vocab_size=args.output_vocab_size,
            embed_dim=ckpt["config"]["embed_dim"],
            hidden_dim=ckpt["config"]["hidden_dim"],
            num_layers=ckpt["config"]["num_layers"],
            dropout=ckpt["config"]["dropout"],
        ).to(device)

        model.load_state_dict(ckpt["model_state"])
        model.eval()

        criterion = torch.nn.BCEWithLogitsLoss()

        chunk_ids = list_chunk_ids(args.chunks_dir)
        if len(chunk_ids) == 0:
            raise FileNotFoundError(f"No chunk files found in {args.chunks_dir}")

        if args.max_chunks != -1:
            chunk_ids = chunk_ids[-args.max_chunks:]

        print(f"Evaluating on {len(chunk_ids)} chunks: {chunk_ids}")

        total_loss = 0.0
        total_top1 = 0.0
        total_top3 = 0.0
        total_batches = 0

        with torch.inference_mode():
            for cid in tqdm(chunk_ids, desc="Eval chunks"):
                X_word, X_correct, X_wrong, y_final = load_chunk(args.chunks_dir, cid)

                ds = TensorDataset(X_word, X_correct, X_wrong, y_final)
                loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

                for batch_word, batch_correct, batch_wrong, batch_y in loader:
                    batch_word = batch_word.to(device).int()
                    batch_correct = batch_correct.to(device).float()
                    batch_wrong = batch_wrong.to(device).float()
                    batch_y = batch_y.to(device).float()

                    logits = model(batch_word, batch_wrong, batch_correct)
                    loss = criterion(logits, batch_y)

                    total_loss += loss.item()
                    total_top1 += topk_hit_rate(logits, batch_y, k=1)
                    total_top3 += topk_hit_rate(logits, batch_y, k=3)
                    total_batches += 1

        avg_loss = total_loss / max(total_batches, 1)
        avg_top1 = total_top1 / max(total_batches, 1)
        avg_top3 = total_top3 / max(total_batches, 1)

        print(f"\nValidation loss: {avg_loss:.4f}")
        print(f"Validation Top-1 hit rate: {avg_top1:.4f}")
        print(f"Validation Top-3 hit rate: {avg_top3:.4f}\n")

        mlflow.log_metrics({
            "val_loss": avg_loss,
            "val_top1_hit": avg_top1,
            "val_top3_hit": avg_top3
        })


if __name__ == "__main__":
    main()