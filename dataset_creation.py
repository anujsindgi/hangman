from tqdm import tqdm
import torch
from itertools import combinations
from random import sample
import random
import os

LETTERS = list("abcdefghijklmnopqrstuvwxyz")


def make_correct_vec(masked_word, output_dict, output_input_size=26):
    v = torch.zeros(output_input_size, dtype=torch.uint8)
    for ch in masked_word:
        if ch != "_" and ch in output_dict:
            v[output_dict[ch]] = 1
    return v


def make_wrong_vec(word, output_dict, output_input_size=26):
    wrong_k = random.randint(0, 8)

    v = torch.zeros(output_input_size, dtype=torch.uint8)
    letters_in_word = set(word)

    wrong_candidates = [ch for ch in LETTERS if ch not in letters_in_word]

    if len(wrong_candidates) > 0:
        wrong_k_actual = min(wrong_k, len(wrong_candidates))
        wrong_sample = sample(wrong_candidates, wrong_k_actual)

        for ch in wrong_sample:
            v[output_dict[ch]] = 1

    return v


def flush_chunk(X_word, X_correct, X_wrong, Y_word, chunk_id, out_dir="./data/chunks"):
    """
    Saves one chunk to disk and clears memory.
    """
    X_word_t = torch.tensor(X_word, dtype=torch.uint8)       # (N, MAXLEN)
    X_correct_t = torch.stack(X_correct).to(torch.uint8)     # (N, 26)
    X_wrong_t = torch.stack(X_wrong).to(torch.uint8)         # (N, 26)
    y_final_t = torch.stack(Y_word).to(torch.uint8)          # (N, 26)

    torch.save(X_word_t, f"{out_dir}/X_word_{chunk_id:03d}.pt")
    torch.save(X_correct_t, f"{out_dir}/X_correct_{chunk_id:03d}.pt")
    torch.save(X_wrong_t, f"{out_dir}/X_wrong_{chunk_id:03d}.pt")
    torch.save(y_final_t, f"{out_dir}/y_final_{chunk_id:03d}.pt")

    print(f"\n Saved chunk {chunk_id:03d} | Samples: {X_word_t.shape[0]}\n")


def main():
    random.seed(42)

    # Output folder
    out_dir = "./data/chunks"
    os.makedirs(out_dir, exist_ok=True)

    # Read input words
    bow = []
    with open("./data/words_250000_train.txt", "r") as words:
        for w in words:
            bow.append(w.strip().lower())

    # Create dictionaries
    input_space = "_abcdefghijklmnopqrstuvwxyz"
    input_dict = {ch: i + 1 for i, ch in enumerate(input_space)}  # '_'=1, a=2..z=27

    output_space = "abcdefghijklmnopqrstuvwxyz"
    output_dict = {ch: i for i, ch in enumerate(output_space)}   # a=0..z=25

    MAXLEN = 28
    PAD_ID = 0
    output_size = 26

    # Chunk settings (tune this)
    CHUNK_SIZE = 500_000      # number of samples per chunk written to disk
    SKIP_STEP = 3             # mask sizes: 1, 4, 7, ... (because i = 0,3,6)

    X_word, X_correct, X_wrong, Y_word = [], [], [], []
    chunk_id = 0
    total_samples = 0

    for word in tqdm(bow, desc="Generating samples"):
        unique_letters = list(set(word))
        if len(unique_letters) < 2:
            continue

        # mask sizes: 1, 4, 7, ...
        for i in range(0, len(unique_letters), SKIP_STEP):
            for j in combinations(unique_letters, i + 1):
                # masked word
                my_word = word
                for ch in j:
                    my_word = my_word.replace(ch, "_")

                # encode masked word
                word_list = [input_dict.get(ch, PAD_ID) for ch in my_word]

                # pad/truncate
                word_list = word_list[:MAXLEN]
                if len(word_list) < MAXLEN:
                    word_list += [PAD_ID] * (MAXLEN - len(word_list))

                # multi-label target (letters missing)
                y_vec = torch.zeros(output_size, dtype=torch.uint8)
                for ch in j:
                    y_vec[output_dict[ch]] = 1

                correct_vec = make_correct_vec(my_word, output_dict, output_size)
                wrong_vec = make_wrong_vec(word, output_dict, output_input_size=output_size)

                X_word.append(word_list)
                X_correct.append(correct_vec)
                X_wrong.append(wrong_vec)
                Y_word.append(y_vec)

                total_samples += 1

                # flush chunk to disk
                if len(X_word) >= CHUNK_SIZE:
                    flush_chunk(X_word, X_correct, X_wrong, Y_word, chunk_id, out_dir=out_dir)
                    chunk_id += 1
                    X_word, X_correct, X_wrong, Y_word = [], [], [], []

    # Save remaining samples
    if len(X_word) > 0:
        flush_chunk(X_word, X_correct, X_wrong, Y_word, chunk_id, out_dir=out_dir)
        chunk_id += 1

    print("Dataset creation completed.")
    print(f"Total samples created: {total_samples}")
    print(f"Total chunks saved: {chunk_id}")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()
