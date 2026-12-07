
import os
from functools import partial

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from functions import run_tuning
from utils import IntentsAndSlots, Lang, collate_fn, create_dev_split, load_data

if __name__ == "__main__":
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
    DATASET_DIR = os.path.join("dataset", "ATIS")

    tmp_train_raw = load_data(os.path.join(DATASET_DIR, "train.json"))
    test_raw = load_data(os.path.join(DATASET_DIR, "test.json"))
    train_raw, dev_raw = create_dev_split(tmp_train_raw, portion=0.10)

    corpus = train_raw + dev_raw + test_raw
    # sorted: the order of a set of strings changes at every Python start, and so would the label ids
    slots = sorted(set(sum([line['slots'].split() for line in corpus], []))) # get all slots in the corpus
    intents = sorted(set([line['intent'] for line in corpus])) # get all intents in the corpus
    lang = Lang(intents, slots)

    os.makedirs("bin", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    def get_tune(model_name, **tokenizer_kwargs):
        """Tokenizes the 3 splits with the tokenizer of `model_name` and returns run_tuning bound to their loaders."""
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
        if tokenizer.pad_token is None: # GPT2 has no pad token (as in LAB05)
            tokenizer.pad_token = tokenizer.eos_token

        def collate(batch):
            return collate_fn(batch, device=DEVICE, pad_token_id=tokenizer.pad_token_id)

        train_loader = DataLoader(IntentsAndSlots(train_raw, lang, tokenizer), batch_size=128, collate_fn=collate, shuffle=True)
        dev_loader = DataLoader(IntentsAndSlots(dev_raw, lang, tokenizer), batch_size=64, collate_fn=collate)
        test_loader = DataLoader(IntentsAndSlots(test_raw, lang, tokenizer), batch_size=64, collate_fn=collate)
        return partial(
            run_tuning, lang=lang, device=DEVICE,
            train_loader=train_loader, dev_loader=dev_loader, test_loader=test_loader,
        )

    # TODO (exercise 2.B): experiments, one model at a time (see README)
    # BERT
    # tune = get_tune("bert-base-uncased")
    # config = {"arch": "bert", "model_name": "bert-base-uncased", "lr": 5e-5, "dropout": 0.1}
    # config, best_f1, _ = tune("lr", [...], config, -1)
    #
    # GPT2: add_prefix_space is required by the GPT2 tokenizer with pre-split words
    # tune = get_tune("openai-community/gpt2", add_prefix_space=True)
    # config = {"arch": "gpt2", "model_name": "openai-community/gpt2", "lr": 5e-5, "dropout": 0.1}
    # config, best_f1, _ = tune("lr", [...], config, -1)
