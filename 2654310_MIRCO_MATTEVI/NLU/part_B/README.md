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
- GPT2's final hidden states have a large norm (~200-400), so its new output layers start with
  large wrong logits and training starts slower than BERT's.

## Results
