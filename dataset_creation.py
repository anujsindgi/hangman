from tqdm import tqdm
import torch
from itertools import combinations

def main():
    #Read input data/dictionary of words into bow
    bow = []
    with open(r"./data/words_250000_train.txt", "r") as words:
        for word in words:
            bow.append(word[:-2])

    #Creating dictionary to map characters to integers and vice versa
    input_space = '_abcdefghijklmnopqrstuvwxyz'
    input_dict = {l:n+1 for n,l in enumerate(input_space)}

    output_space = 'abcdefghijklmnopqrstuvwxyz'
    output_dict = {l:n for n,l in enumerate(output_space)}

    MAXLEN = 28
    PAD_ID = 0  # must match padding_idx=0 in embedding
    input_vocab_size = len(input_dict) + 1  # +1 for padding index 0
    output_input_size = 26  # only a-z for output

    X_word = []
    Y_word = []  # multi-label targets

    for word in tqdm(bow):
        unique_letters = list(set(word))
        i = 0

        while i < len(unique_letters):
            for j in combinations(unique_letters, i + 1):  # j is a tuple of masked letters
                my_word = word
                for ch in j:
                    my_word = my_word.replace(ch, '_')

                # input sequence (masked word)
                word_list = [input_dict[ch] for ch in my_word]
                if len(word_list) > MAXLEN:
                    word_list = word_list[:MAXLEN]
                else:
                    word_list = word_list + [PAD_ID] * (MAXLEN - len(word_list))

                # multi-label target: all letters that were masked in this sample
                y_vec = torch.zeros(output_input_size, dtype=torch.uint8)
                for ch in j:
                    y_vec[output_dict[ch]] = 1

                X_word.append(word_list)
                Y_word.append(y_vec)

            i += 3 # skips some combinations to reduce dataset size

    # X = indices → must be int32/int64 for embedding
    X_final = torch.tensor(X_word, dtype=torch.uint8)

    # Y = multi-hot → float for BCEWithLogitsLoss; pickling as uint8 to save space
    y_final = torch.stack(Y_word).to(torch.uint8)   # shape: (N, vocab_size)

    torch.save(X_final, "./data/X_final.pt")
    torch.save(y_final, "./data/y_final.pt")

    print("Dataset creation completed.")

if __name__ == "__main__":
    main()