# Fine-tuning, evaluation and tuning helpers for the pretrained GPT2/BERT joint
# intent classification / slot filling models.

import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report
from tqdm import tqdm

from conll import evaluate
from model import JointBERT, JointGPT2
from utils import PAD_LABEL

MODELS = {"bert": JointBERT, "gpt2": JointGPT2}

def train_loop(data, optimizer, criterion_slots, criterion_intents, model):
    """
    Runs one training epoch over `data`, summing the slot and intent losses.

    Args:
        data: DataLoader yielding batches from utils.collate_fn.
        optimizer: optimizer updating the model's parameters.
        criterion_slots: slot-filling loss function (CrossEntropyLoss, ignores PAD_LABEL).
        criterion_intents: intent classification loss function.
        model: the JointBERT or JointGPT2 model being trained.
    Returns:
        List of per-batch joint losses.
    """
    # TODO (exercise 2.B): same as Part 2.A's train_loop, with
    # model(batch['input_ids'], batch['attention_mask']) as forward pass.
    raise NotImplementedError


def eval_loop(data, criterion_slots, criterion_intents, model, lang):
    """
    Evaluates the model on `data` without updating its weights:
    slot F1 (conll) and intent classification report.

    The sub-token predictions are collapsed back to one label per word before scoring:
    only the sub-token holding the word's label (the one whose ground truth is not
    PAD_LABEL) is decoded, so conll sees the original words.

    Args:
        data: DataLoader yielding batches from utils.collate_fn.
        criterion_slots: slot-filling loss function (CrossEntropyLoss, ignores PAD_LABEL).
        criterion_intents: intent classification loss function.
        model: the JointBERT or JointGPT2 model being evaluated.
        lang: utils.Lang instance, used to decode ids back to labels.
    Returns:
        Tuple (slot_results, intent_report, loss_array):
            slot_results: conll.evaluate() output (dict with per-class + "total" P/R/F1).
            intent_report: sklearn classification_report() output_dict.
            loss_array: list of per-batch joint losses.
    """
    # TODO (exercise 2.B): mirror Part 2.A's eval_loop; for each sequence keep the
    # positions where y_slots != PAD_LABEL and pair them with batch['words'].
    raise NotImplementedError


def train_and_evaluate_model(
    model,
    optimizer,
    criterion_slots,
    criterion_intents,
    train_loader,
    dev_loader,
    test_loader,
    lang,
    n_epochs=20,
    patience=3,
):
    """
    Trains `model` with early stopping on dev-set slot F1, then reports test performance.

    Args:
        model: the JointBERT or JointGPT2 model to train.
        optimizer: optimizer updating the model's parameters.
        criterion_slots, criterion_intents: loss functions.
        train_loader, dev_loader, test_loader: DataLoaders for each split.
        lang: utils.Lang instance, needed by eval_loop.
        n_epochs: maximum number of training epochs.
        patience: number of consecutive non-improving evals before stopping early.
    Returns:
        Tuple (best_model, best_f1, results_test, intent_test, history), where
        history is a dict with "sampled_epochs", "losses_train", "losses_dev".
    """
    losses_train = []
    losses_dev = []
    sampled_epochs = []
    best_f1 = -1 # so that a model is always kept, even if dev F1 stays 0
    best_loss_dev = float('inf')
    best_model = None
    current_patience = patience

    pbar = tqdm(range(n_epochs))
    for epoch in pbar:
        loss = train_loop(train_loader, optimizer, criterion_slots, criterion_intents, model)
        if epoch % 1 == 0: # sample every epoch
            sampled_epochs.append(epoch)
            losses_train.append(np.asarray(loss).mean())

            results_dev, intent_res, loss_dev = eval_loop(
                dev_loader, criterion_slots, criterion_intents, model, lang
            )
            losses_dev.append(np.asarray(loss_dev).mean())
            pbar.set_description(
                f"Slot F1: {results_dev['total']['f']:.2f}; Intent Acc: {intent_res['accuracy']:.2f}"
            )

            # the model is selected on dev slot F1, but patience is also reset when the dev loss
            # improves (same criterion as Part 2.A)
            improved = False
            f1 = results_dev['total']['f']
            if f1 > best_f1:
                best_f1 = f1
                best_model = copy.deepcopy(model).to('cpu')
                improved = True
            if losses_dev[-1] < best_loss_dev:
                best_loss_dev = losses_dev[-1]
                improved = True

            if improved:
                current_patience = patience
            else:
                current_patience -= 1

            if current_patience <= 0: # early stopping
                break

    device = next(model.parameters()).device
    best_model.to(device)
    results_test, intent_test, _ = eval_loop(test_loader, criterion_slots, criterion_intents, best_model, lang)

    history = {
        "sampled_epochs": sampled_epochs,
        "losses_train": losses_train,
        "losses_dev": losses_dev,
    }
    return best_model, best_f1, results_test, intent_test, history


def save_model(path, model, lang, config):
    """
    Saves the model weights together with the configuration and vocabularies needed to reload it.

    Args:
        path: destination file.
        model: the JointBERT or JointGPT2 model.
        lang: utils.Lang instance whose slot/intent vocabularies are saved.
        config: configuration of the model, dict with "arch", "model_name", "lr" and "dropout".
    """
    saving_object = {
        "model": model.state_dict(),
        "config": config,
        "slot2id": lang.slot2id,
        "intent2id": lang.intent2id,
    }
    torch.save(saving_object, path)


def plot_losses(history, path, title='Train and Dev Losses'):
    """
    Saves the training and dev loss curves collected by train_and_evaluate_model to `path`.

    Args:
        history: the `history` dict returned by train_and_evaluate_model.
        path: destination image file.
        title: title of the plot.
    """
    import matplotlib
    matplotlib.use("Agg") # Render plots directly to image files
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8, 5))
    fig.patch.set_facecolor('white')
    plt.title(title)
    plt.ylabel('Loss')
    plt.xlabel('Epochs')
    plt.plot(history["sampled_epochs"], history["losses_train"], label='Train loss')
    plt.plot(history["sampled_epochs"], history["losses_dev"], label='Dev loss')
    plt.legend()
    fig.savefig(path)
    plt.close(fig) # otherwise every new plot is drawn on top of the previous ones


def multiple_runs(train_loader, dev_loader, test_loader, lang, config,
                  device, n_epochs=20, runs=5, patience=3):
    """
    Fine-tunes the pretrained model `runs` times and aggregates dev and test performance.

    Every run starts again from the pretrained weights; only the new output layers,
    dropout masks and batch order change with the seed.

    Args:
        train_loader, dev_loader, test_loader: DataLoaders for each split (tokenized
            with the tokenizer of config["model_name"]).
        lang: utils.Lang instance.
        config: dict with "arch" (key of MODELS), "model_name", "lr" and "dropout".
        device: torch device to build each model on.
        n_epochs: maximum number of training epochs per run.
        runs: number of independent training runs (seeded 0 .. runs-1).
        patience: early-stopping patience per run.
    Returns:
        dict with:
            "dev_f1s", "test_f1s", "test_accs": numpy arrays, one entry per run.
            "best_model", "history": model and loss history of the run with the best dev slot F1.
    """
    n_slots = len(lang.slot2id)
    n_intents = len(lang.intent2id)

    dev_f1s, test_f1s, test_accs = [], [], []
    best_run_f1, best_run_model, best_run_history = -1, None, None
    for seed in tqdm(range(runs)):
        # run i always uses seed i: every candidate sees the same initializations and batch
        # orders, so differences between candidates are not due to the random seed
        torch.manual_seed(seed)
        model = MODELS[config["arch"]](
            config["model_name"], n_slots, n_intents, dropout=config["dropout"]
        ).to(device)

        optimizer = optim.AdamW(model.parameters(), lr=config["lr"])
        criterion_slots = nn.CrossEntropyLoss(ignore_index=PAD_LABEL)
        criterion_intents = nn.CrossEntropyLoss()

        run_model, run_f1, results_test, intent_test, history = train_and_evaluate_model(
            model, optimizer, criterion_slots, criterion_intents,
            train_loader, dev_loader, test_loader, lang, n_epochs=n_epochs, patience=patience,
        )
        dev_f1s.append(run_f1)
        test_f1s.append(results_test['total']['f'])
        test_accs.append(intent_test['accuracy'])

        if run_f1 > best_run_f1:
            best_run_f1, best_run_model, best_run_history = run_f1, run_model.to('cpu'), history

    res = {
        "dev_f1s": np.asarray(dev_f1s),
        "test_f1s": np.asarray(test_f1s),
        "test_accs": np.asarray(test_accs),
        "best_model": best_run_model,
        "history": best_run_history,
    }
    print('Dev Slot F1', round(res["dev_f1s"].mean(), 3), '+-', round(res["dev_f1s"].std(), 3))
    print('Test Slot F1', round(res["test_f1s"].mean(), 3), '+-', round(res["test_f1s"].std(), 3))
    print('Test Intent Acc', round(res["test_accs"].mean(), 3), '+-', round(res["test_accs"].std(), 3))
    return res


def format_results(res):
    """
    Formats the output of multiple_runs as a single README line (mean +- std over runs).

    Args:
        res: dict returned by multiple_runs.
    Returns:
        the formatted string.
    """
    return (
        f"dev slot F1: {res['dev_f1s'].mean():.4f} +- {res['dev_f1s'].std():.4f} | "
        f"test slot F1: {res['test_f1s'].mean():.4f} +- {res['test_f1s'].std():.4f} | "
        f"test intent acc: {res['test_accs'].mean():.4f} +- {res['test_accs'].std():.4f}"
    )


def run_tuning(name, values, config, best_f1, lang, device, train_loader, dev_loader, test_loader, runs=5):
    """
    Tunes a single hyperparameter: trains one candidate per value of `name`, keeping all the
    other hyperparameters fixed to `config`. A value is accepted only if it improves the mean
    dev slot F1 (same procedure as Part 2.A).

    Args:
        name: hyperparameter to tune ("lr" or "dropout").
        values: candidate values for `name`.
        config: current best configuration, dict with "arch", "model_name", "lr" and "dropout".
        best_f1: mean dev slot F1 to beat.
        lang: utils.Lang instance.
        device: torch device to train on.
        train_loader, dev_loader, test_loader: DataLoaders for each split.
        runs: number of independent training runs per candidate.
    Returns:
        Tuple (best_config, best_f1, best_res), where best_res is the multiple_runs dict of
        the accepted candidate (None if no value beats `best_f1`).
    """
    best_config = config
    best_res = None
    arch = config["arch"] # prefix of plots and checkpoints, both models are tuned in the same folder

    with open("README.md", "a") as f:
        f.write(f"\n[{arch} {name} tuning] starting from {config} (dev slot F1 to beat: {best_f1:.4f})\n")

    for value in values:
        candidate = {**config, name: value}
        start = time.time()
        res = multiple_runs(train_loader, dev_loader, test_loader, lang, candidate, device, runs=runs)
        minutes = (time.time() - start) / 60

        with open("README.md", "a") as f:
            f.write(f"{name}={value} | {format_results(res)} | {minutes:.1f} min\n")
        plot_losses(
            res["history"], os.path.join("plots", f"{arch}_{name}{value}.png"),
            title=f"{arch} {name}={value} (best of {runs} runs)",
        )

        if res["dev_f1s"].mean() > best_f1:
            best_f1, best_res, best_config = res["dev_f1s"].mean(), res, candidate

    with open("README.md", "a") as f:
        if best_res is None:
            f.write(f"--> no {name} improves the dev slot F1, kept {name}={config[name]}\n")
        else:
            f.write(f"--> best {name}={best_config[name]} | {format_results(best_res)}\n")
    if best_res is not None:
        save_model(os.path.join("bin", f"{arch}_{name}{best_config[name]}.pt"), best_res["best_model"], lang, best_config)

    return best_config, best_f1, best_res
