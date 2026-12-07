# Data loading and preprocessing for fine-tuning pretrained GPT2/BERT on ATIS.

import json
from collections import Counter

import torch.utils.data as data
from sklearn.model_selection import train_test_split

# Label id ignored by nn.CrossEntropyLoss (chosen as Hugging Face convention) 
PAD_LABEL = -100


def load_data(path):
    """
    Loads an ATIS split from a JSON file.

    Args:
        path: path to the dataset.
    Returns:
        List of dicts, each with "utterance", "slots" and "intent" keys.
    """
    with open(path) as f:
        dataset = json.loads(f.read())
    return dataset


def create_dev_split(train_raw, portion=0.10):
    """
    Creates a stratified dev split out of the training set (ATIS has no dev set).

    Intents occurring only once are kept in the training set, since they can't
    be split across train/dev while preserving stratification (= proportions).

    Args:
        train_raw: list of ATIS training examples.
        portion: fraction of the (splittable) training data to use as dev set.
    Returns:
        Tuple (train_raw, dev_raw).
    """
    intents = [x['intent'] for x in train_raw] # stratify on intents
    count_y = Counter(intents)

    labels = []
    inputs = []
    mini_train = [] # intents to keep in the training set

    for id_y, y in enumerate(intents):
        if count_y[y] > 1: # only splittable intents (more than one occurrence)
            inputs.append(train_raw[id_y])
            labels.append(y)
        else:
            mini_train.append(train_raw[id_y]) # keep in the training set

    # Randomly split
    x_train, x_dev, _, _ = train_test_split(
        inputs, labels, test_size=portion, random_state=42, shuffle=True, stratify=labels
    )
    x_train.extend(mini_train)
    return x_train, x_dev


class Lang:
    """
    Builds and stores the slot/intent <-> id vocabularies (no word <-> vocabulary), plus their inverse mappings.
    """

    def __init__(self, intents, slots):
        """
        Args:
            intents: sorted iterable of all intent labels (train+dev+test).
            slots: sorted iterable of all slot labels (train+dev+test).
        """
        self.slot2id = {slot: i for i, slot in enumerate(slots)}
        self.intent2id = {intent: i for i, intent in enumerate(intents)}
        self.id2slot = {v: k for k, v in self.slot2id.items()}
        self.id2intent = {v: k for k, v in self.intent2id.items()}


def align_labels_with_tokens(word_ids, word_labels, pad_label=PAD_LABEL):
    """
    Projects word-level slot labels onto a tokenizer's sub-word tokens.

    Following the Joint BERT paper, only one sub-token of each word keeps its slot
    label (the first one); every other sub-token, and the special tokens such as
    [CLS]/[SEP] (whose `word_ids` entry is None), get `pad_label`, so the loss
    never scores them and they are skipped when decoding the predictions.

    Args:
        word_ids: output of the tokenizer's `BatchEncoding.word_ids(i)` for
            one example: one entry per sub-word token, None for special tokens.
        word_labels: slot label ids, one per whitespace-separated word.
        pad_label: label id ignored by the loss.
    Returns:
        List of label ids, one per sub-word token (same length as word_ids).
    """
    # TODO (exercise 2.B): for each id in word_ids, emit word_labels[id] the
    # first time that word index is seen, and pad_label for every subsequent
    # sub-token of the same word (and for None entries).
    raise NotImplementedError


class IntentsAndSlots(data.Dataset):
    """Tokenizes raw ATIS examples with a pretrained tokenizer and aligns their slot labels to the sub-tokens."""

    def __init__(self, dataset, lang, tokenizer):
        """
        Args:
            dataset: list of raw ATIS examples.
            lang: Lang instance, maps slot/intent labels to ids.
            tokenizer: the pretrained model's tokenizer (GPT2 needs add_prefix_space=True
                to accept pre-split words).
        """
        # TODO (exercise 2.B): tokenize every utterance.split() with
        # is_split_into_words=True, align its slot ids with align_labels_with_tokens,
        # and keep input_ids, aligned slot ids, intent id and the words (needed by conll).
        raise NotImplementedError


def collate_fn(data, device, pad_token_id):
    """
    Pads a batch of tokenized utterances and their aligned slot labels.

    Args:
        data: list of samples from IntentsAndSlots.
        device: torch device to move the batch tensors to.
        pad_token_id: the tokenizer's pad id, used for the input ids
            (slot labels are padded with PAD_LABEL).
    Returns:
        Dict with "input_ids", "attention_mask", "y_slots", "intents" tensors
        and the "words" of every utterance.
    """
    # TODO (exercise 2.B): right-pad input_ids with pad_token_id and slots with
    # PAD_LABEL, attention_mask = 1 on real tokens, as in Part 2.A's collate_fn.
    raise NotImplementedError
