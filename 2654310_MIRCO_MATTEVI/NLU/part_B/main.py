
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

    loaders_cache = {} # every tokenization is built only once

    def get_loaders(config):
        """
        Returns the (train, dev, test) DataLoaders tokenized as required by `config`:
        tokenizer of config["model_name"], sub-token carrying the slot label
        (config["subtoken"]) and eos appended for the intent (config["gpt2_cls"]).
        """
        subtoken = config.get("subtoken", "first") # BERT: always "first" (as in the paper)
        append_eos = config.get("gpt2_cls", False) # BERT: has its own [CLS]
        key = (config["model_name"], subtoken, append_eos)
        if key not in loaders_cache:
            if config["arch"] == "gpt2":
                # GPT2's tokenizer needs add_prefix_space to accept pre-split words, and has
                # no pad token: padding is masked out anyway by the attention mask
                tokenizer = AutoTokenizer.from_pretrained(config["model_name"], add_prefix_space=True)
                tokenizer.pad_token = tokenizer.eos_token
            else:
                tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

            def collate(batch):
                return collate_fn(batch, device=DEVICE, pad_token_id=tokenizer.pad_token_id)

            train_dataset = IntentsAndSlots(train_raw, lang, tokenizer, subtoken, append_eos)
            dev_dataset = IntentsAndSlots(dev_raw, lang, tokenizer, subtoken, append_eos)
            test_dataset = IntentsAndSlots(test_raw, lang, tokenizer, subtoken, append_eos)

            loaders_cache[key] = (
                DataLoader(train_dataset, batch_size=128, collate_fn=collate, shuffle=True),
                DataLoader(dev_dataset, batch_size=64, collate_fn=collate),
                DataLoader(test_dataset, batch_size=64, collate_fn=collate),
            )
        return loaders_cache[key]

    tune = partial(run_tuning, lang=lang, device=DEVICE, get_loaders=get_loaders)

    # BERT (encoder-only), as in the Joint BERT paper
    config = {"arch": "bert", "model_name": "bert-base-uncased", "lr": 5e-5, "dropout": 0.1}
    best_f1 = -1

    # 0: learning rate tuning: typical BERT fine-tuning range, extended above 1e-4 since with
    # batch size 128 (4x the batch 32 of the BERT recipe) a larger learning rate is expected
    # config, best_f1, _ = tune("lr", [1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 5e-4], config, best_f1)
    # result of the lr sweep above (see README): lr=3e-5, mean dev slot F1 0.9831
    config, best_f1 = {**config, "lr": 3e-5}, 0.9831

    # 1: dropout before the output layers
    # config, best_f1, _ = tune("dropout", [0.0, 0.3], config, best_f1)

    # GPT2 (decoder-only): first vs last sub-token for the slots, last word vs appended eos for the intent
    config = {"arch": "gpt2", "model_name": "openai-community/gpt2", "lr": 5e-5, "dropout": 0.1,
              "subtoken": "first", "gpt2_cls": False}
    best_f1 = -1

    # 0: learning rate tuning: the BERT grid up to
    # 3e-4 (BERT degrades above it); GPT2's new output layers start from large logits
    # config, best_f1, _ = tune("lr", [1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 5e-4, 1e-3], config, best_f1)
    # for completeness, the step 0 grid extended with the larger lrs of step 2b, on the same
    # configuration (subtoken=first, gpt2_cls=False, best lr 3e-4 with mean dev slot F1 0.9675).
    # Only reported: the result does not change the configuration of the next steps
    tune("lr", [5e-4, 1e-3], {**config, "lr": 3e-4}, 0.9675)
    # 1: sub-token carrying the slot label: the last one is the only one that has seen the whole word
    # config, best_f1, _ = tune("subtoken", ["last"], config, best_f1)
    # 2: intent read on an appended eos token instead of the last word
    # config, best_f1, _ = tune("gpt2_cls", [True], config, best_f1)
    # results of steps 0-2 above (see README): lr=3e-4, subtoken=last, gpt2_cls=True, mean dev slot F1 0.9753
    config = {**config, "lr": 3e-4, "subtoken": "last", "gpt2_cls": True}
    best_f1 = 0.9753

    # 2b: the best lr of step 0 (3e-4) was the largest of the grid, so larger values are tried
    # too, on the current best configuration (readjusting the lr after the other changes)
    config, best_f1, _ = tune("lr", [5e-4, 1e-3], config, best_f1)
    # 3: dropout before the output layers
    # config, best_f1, _ = tune("dropout", [0.0, 0.3], config, best_f1)
