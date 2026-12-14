# Data loading and preprocessing for fine-tuning pretrained GPT2/BERT on ATIS.

import json
from collections import Counter

import torch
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


def align_labels_with_tokens(word_ids, word_labels, subtoken="first", pad_label=PAD_LABEL):
    """
    Projects word-level slot labels onto a tokenizer's sub-word tokens.

    Only one sub-token of each word keeps its slot
    label; every other sub-token, and the special tokens such as [CLS]/[SEP] (whose
    `word_ids` entry is None), get `pad_label`, so the loss never scores them and
    they are skipped when decoding the predictions.

    Args:
        word_ids: output of the tokenizer's `BatchEncoding.word_ids()` for
            one example: one entry per sub-word token, None for special tokens.
        word_labels: slot label ids, one per whitespace-separated word.
        subtoken: which sub-token of a word carries its label: "first" or "last" (with GPT2's causal attention, the only one that has
            seen the whole word).
        pad_label: label id ignored by the loss.
    Returns:
        List of label ids, one per sub-word token (same length as word_ids).
    """
    labels = [pad_label] * len(word_ids)
    for i, word_id in enumerate(word_ids):
        if word_id is None: # special token, no word -> no label
            continue
        if subtoken == "first":
            is_selected = (i == 0 or word_ids[i - 1] != word_id) # true if first sub-token of its word
        else:
            is_selected = (i == len(word_ids) - 1 or word_ids[i + 1] != word_id) # true if last sub-token of its word
        if is_selected:
            labels[i] = word_labels[word_id] # assign labels only to subtokens that carry the word's label
    return labels


class IntentsAndSlots(data.Dataset):
    """Tokenizes raw ATIS examples with a pretrained tokenizer and aligns their slot labels to the sub-tokens."""

    def __init__(self, dataset, lang, tokenizer, subtoken="first", append_eos=False):
        """
        Args:
            dataset: list of raw ATIS examples.
            lang: Lang instance, maps slot/intent labels to ids.
            tokenizer: the pretrained model's (fast) tokenizer. GPT2's needs
                add_prefix_space=True to accept pre-split words.
            subtoken: which sub-token of a word carries its label ("first" or "last").
            append_eos: append the tokenizer's eos token at the end of every utterance,
                to be used for intent classification (GPT2 only: as the CLS token of
                Part 2.A, it has no slot label).
        """
        self.words = [] # original words, needed by conll to score the slots
        self.input_ids = []
        self.slot_ids = []
        self.intent_ids = []

        for x in dataset:
            words = x['utterance'].split()
            # is_split_into_words: the input of the tokenizer is one utterance already split into the ATIS
            # words (not a batch of sentences), so the tokenizer only splits each word into
            # sub-tokens and word_ids()[i] is the ATIS index of the word of sub-token i
            # (so it keeps the ATIS indexing). From a string, the tokenizer would choose its own
            # word boundaries ("'s" -> "'" + "s", "st." -> "st" + "."; GPT2 also "dc10" -> "dc" + "10"),
            # shifting the indices of the following words with respect to their labels
            encoding = tokenizer(words, is_split_into_words=True)
            input_ids = encoding['input_ids']
            word_labels = [lang.slot2id[s] for s in x['slots'].split()]
            slot_ids = align_labels_with_tokens(encoding.word_ids(), word_labels, subtoken)
            if append_eos:
                input_ids = input_ids + [tokenizer.eos_token_id]
                slot_ids = slot_ids + [PAD_LABEL]

            self.words.append(words)
            self.input_ids.append(input_ids)
            self.slot_ids.append(slot_ids)
            self.intent_ids.append(lang.intent2id[x['intent']])

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        input_ids = torch.LongTensor(self.input_ids[idx])
        slots = torch.LongTensor(self.slot_ids[idx])
        intent = self.intent_ids[idx]
        return {'input_ids': input_ids, 'slots': slots, 'intent': intent, 'words': self.words[idx]}


def collate_fn(data, device, pad_token_id):
    """
    Right-pads a batch of tokenized utterances and their aligned slot labels.

    Args:
        data: list of samples from IntentsAndSlots.
        device: torch device to move the batch tensors to.
        pad_token_id: the tokenizer's pad id, used for the input ids
            (slot labels are padded with PAD_LABEL).
    Returns:
        Dict with "input_ids", "attention_mask", "y_slots", "intents" tensors
        and the "words" of every utterance.
    """
    lengths = [len(d['input_ids']) for d in data]
    max_len = max(lengths)
    input_ids = torch.LongTensor(len(data), max_len).fill_(pad_token_id)
    y_slots = torch.LongTensor(len(data), max_len).fill_(PAD_LABEL)
    # built from the lengths, not from input_ids != pad_token_id: for GPT2 the pad token
    # is the eos token, which may also be appended as a real token (append_eos)
    attention_mask = torch.zeros(len(data), max_len, dtype=torch.long)
    # Fill the tensors with the actual data (before this it was only padding)
    for i, d in enumerate(data):
        end = lengths[i]
        input_ids[i, :end] = d['input_ids']
        y_slots[i, :end] = d['slots']
        attention_mask[i, :end] = 1

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "y_slots": y_slots.to(device),
        "intents": torch.LongTensor([d['intent'] for d in data]).to(device),
        "words": [d['words'] for d in data],
    }
