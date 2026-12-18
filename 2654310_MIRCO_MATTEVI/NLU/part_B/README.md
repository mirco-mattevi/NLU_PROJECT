# Part 2.B - Fine-tuning pretrained BERT and GPT2 for joint intent classification and slot filling (ATIS)

## Approach

**Models** (`model.py`), following Joint BERT (https://arxiv.org/abs/1902.10909)

- The pretrained backbone (`BertModel` / `GPT2Model`) is fine-tuned together with two new linear
  layers: one tags every sub-token with a slot label, one classifies the intent. Dropout is applied
  before both, and the loss is the unweighted sum of the two cross-entropies, as in Part 2.A.
- BERT intent: `pooler_output`, i.e. the [CLS] state through BERT's pooler (dense + tanh), which
  was pretrained on next sentence prediction. The paper writes the formula on the [CLS] state h1;
  the pooled output is the usual way of using it for classification (Google's BERT classifier, HF
  `BertForSequenceClassification`).
- GPT2 has no [CLS] token and uses causal attention, so only the last real token has seen the
  whole utterance. The intent is read there, either on the last word or on an `<|endoftext|>` token
  appended to every utterance (`gpt2_cls`), which plays the role of the CLS token of Part 2.A.

**Sub-tokenization** (`utils.py`)

- Words are tokenized by each model's own tokenizer (`is_split_into_words=True`), and
  `word_ids()` tells which word every sub-token comes from.
- Each word keeps its slot label on one sub-token only; all the other sub-tokens, special tokens
  ([CLS], [SEP], appended eos) and padding get the label -100, the default `ignore_index` of
  `CrossEntropyLoss`. At evaluation the positions with a label are exactly one per word, so the
  predictions are paired back with the original words for conll.
- BERT uses the first sub-token, as in the paper. For GPT2 the first sub-token has not seen the
  rest of its word ("boston" -> "Ġb" + "oston"), so the last one is also tested (`subtoken`).
- Unlike Part 2.A, -100 is not a slot class: the output layer has no score for padding, so it can
  never be predicted.
- The GPT2 tokenizer needs `add_prefix_space=True` to accept pre-split words, and has no pad
  token, so eos is used (as in LAB05). The attention mask is built from the lengths, not from
  the pad id, because eos can also be a real (appended) token.

**Training and tuning** (`functions.py`): same procedure as Part 2.A

- Each candidate is trained 5 times (run i with seed i), compared on the mean dev slot F1, and the
  test scores are only reported. Patience 3, reset when either the dev slot F1 or the dev loss
  improves; the best-dev model is evaluated on the test set.
- At most 40 epochs (the largest value of the max-epochs grid of Joint BERT), AdamW on all
  parameters. The usual 2-4 epochs of BERT fine-tuning assume batch size 32 on larger datasets:
  here (batch 128, ~4.5k training utterances) an epoch is only ~35 updates. A first lr sweep
  with at most 20 epochs is kept below: lr 1e-5, 3e-5 and 5e-5 took about the same time (~40
  min), a sign that they were stopped by the epoch limit rather than by early stopping, while
  1e-4 finished sooner.
- The GPT2 data options (`subtoken`, `gpt2_cls`) are tuned with `run_tuning` like the other
  hyperparameters: the DataLoaders are built from the configuration (`get_loaders` in `main.py`).
- GPT2 tolerates and prefers a larger lr than BERT. The best values are 3e-4 and 3e-5, but both
  optima are flat: the mean dev slot F1 changes by less than 0.002 in 1e-4 - 5e-4 for GPT2 and in
  3e-5 - 1e-4 for BERT, i.e. within the std over the seeds. The clear difference is outside these
  ranges: at 3e-5 GPT2 is still improving after 40 epochs, at 5e-4 BERT becomes unstable.
  Possible reasons:
  - 3 of its 768 final hidden dimensions are huge and almost constant across tokens (mean |value|
    181, 85, 66 vs a median of 0.3; ~96% of the squared norm, which is ~216 vs ~15 for BERT). The new
    output layers start with large wrong logits (initial max softmax prob 0.41 vs 0.02 for BERT),
    and AdamW steps of size ~lr learn the small, informative dimensions slowly.
  - Its pretraining (next-token prediction, left context only) fits token tagging less than
    BERT's masked LM, so the backbone itself has to change more.

## Results

[bert lr tuning, max 40 epochs] starting from {'arch': 'bert', 'model_name': 'bert-base-uncased', 'lr': 5e-05, 'dropout': 0.1} (dev slot F1 to beat: -1.0000)
lr=1e-05 | dev slot F1: 0.9721 +- 0.0009 | test slot F1: 0.9458 +- 0.0028 | test intent acc: 0.9736 +- 0.0015 | 88.8 min
lr=3e-05 | dev slot F1: 0.9831 +- 0.0019 | test slot F1: 0.9540 +- 0.0017 | test intent acc: 0.9758 +- 0.0015 | 78.1 min
lr=5e-05 | dev slot F1: 0.9822 +- 0.0006 | test slot F1: 0.9532 +- 0.0015 | test intent acc: 0.9725 +- 0.0047 | 48.5 min
lr=0.0001 | dev slot F1: 0.9824 +- 0.0020 | test slot F1: 0.9527 +- 0.0019 | test intent acc: 0.9745 +- 0.0011 | 39.2 min
lr=0.0003 | dev slot F1: 0.9736 +- 0.0031 | test slot F1: 0.9429 +- 0.0028 | test intent acc: 0.9630 +- 0.0044 | 26.3 min
lr=0.0005 | dev slot F1: 0.6780 +- 0.3587 | test slot F1: 0.6451 +- 0.3470 | test intent acc: 0.8688 +- 0.0877 | 20.5 min
--> best lr=3e-05 | dev slot F1: 0.9831 +- 0.0019 | test slot F1: 0.9540 +- 0.0017 | test intent acc: 0.9758 +- 0.0015

(NOTE: lr = 1e-05 reached the cap of 40 epochs every time!)

[gpt2 lr tuning, max 40 epochs] starting from {'arch': 'gpt2', 'model_name': 'openai-community/gpt2', 'lr': 5e-05, 'dropout': 0.1, 'subtoken': 'first', 'gpt2_cls': False} (dev slot F1 to beat: -1.0000)
lr=1e-05 | dev slot F1: 0.8817 +- 0.0083 | test slot F1: 0.8413 +- 0.0112 | test intent acc: 0.9550 +- 0.0036 | 107.9 min
lr=3e-05 | dev slot F1: 0.9529 +- 0.0053 | test slot F1: 0.9062 +- 0.0075 | test intent acc: 0.9651 +- 0.0038 | 107.9 min
lr=5e-05 | dev slot F1: 0.9646 +- 0.0022 | test slot F1: 0.9210 +- 0.0035 | test intent acc: 0.9619 +- 0.0026 | 106.2 min
lr=0.0001 | dev slot F1: 0.9667 +- 0.0017 | test slot F1: 0.9220 +- 0.0045 | test intent acc: 0.9635 +- 0.0040 | 79.7 min
lr=0.0003 | dev slot F1: 0.9675 +- 0.0021 | test slot F1: 0.9229 +- 0.0021 | test intent acc: 0.9635 +- 0.0027 | 53.0 min
lr=0.0005 | dev slot F1: 0.9659 +- 0.0022 | test slot F1: 0.9226 +- 0.0042 | test intent acc: 0.9657 +- 0.0029 | 42.4 min
lr=0.001 | dev slot F1: 0.9630 +- 0.0036 | test slot F1: 0.9157 +- 0.0049 | test intent acc: 0.9592 +- 0.0046 | 42.8 min
--> best lr=0.0003 | dev slot F1: 0.9675 +- 0.0021 | test slot F1: 0.9229 +- 0.0021 | test intent acc: 0.9635 +- 0.0027

(NOTE: lr = 1e-05 and 3e-05 reached the cap of 40 epochs in every run, 5e-05 in 4 of 5, still slowly
improving: with ~35 updates per epoch these lrs converge too slowly, so the lr is chosen for a
40-epoch budget. 1e-4 and 3e-4 stopped early, at 27-32 and 14-26 epochs.)

[gpt2 subtoken tuning, max 40 epochs] starting from {'arch': 'gpt2', 'model_name': 'openai-community/gpt2', 'lr': 0.0003, 'dropout': 0.1, 'subtoken': 'first', 'gpt2_cls': False} (dev slot F1 to beat: 0.9675)
subtoken=last | dev slot F1: 0.9728 +- 0.0040 | test slot F1: 0.9284 +- 0.0062 | test intent acc: 0.9660 +- 0.0041 | 47.0 min
--> best subtoken=last | dev slot F1: 0.9728 +- 0.0040 | test slot F1: 0.9284 +- 0.0062 | test intent acc: 0.9660 +- 0.0041

[gpt2 gpt2_cls tuning, max 40 epochs] starting from {'arch': 'gpt2', 'model_name': 'openai-community/gpt2', 'lr': 0.0003, 'dropout': 0.1, 'subtoken': 'last', 'gpt2_cls': False} (dev slot F1 to beat: 0.9728)
gpt2_cls=True | dev slot F1: 0.9753 +- 0.0029 | test slot F1: 0.9352 +- 0.0044 | test intent acc: 0.9709 +- 0.0023 | 62.2 min
--> best gpt2_cls=True | dev slot F1: 0.9753 +- 0.0029 | test slot F1: 0.9352 +- 0.0044 | test intent acc: 0.9709 +- 0.0023
