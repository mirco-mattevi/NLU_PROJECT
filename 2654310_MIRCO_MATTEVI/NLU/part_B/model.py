# Joint intent classification and slot filling on top of pretrained GPT2 and BERT.

import torch
import torch.nn as nn
from transformers import BertModel, GPT2Model

class JointBERT(nn.Module):
    """BERT encoder with a slot-tagging head and an intent head on the [CLS] token."""

    def __init__(self, model_name, n_slots, n_intents, dropout=0.1):
        """
        Args:
            model_name: HuggingFace id of the pretrained BERT checkpoint
                (e.g. "bert-base-uncased").
            n_slots: number of slot labels.
            n_intents: number of intent labels.
            dropout: dropout probability applied before both output layers.
        """
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.slot_out = nn.Linear(hidden_size, n_slots)
        self.intent_out = nn.Linear(hidden_size, n_intents)

    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids: sub-token ids, shape (B, L).
            attention_mask: 1 on real tokens, 0 on padding, shape (B, L).
        Returns:
            Tuple (slots, intent): per-token logits (B, L, n_slots), per-utterance logits (B, n_intents).
        """
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        slots = self.slot_out(self.dropout(outputs.last_hidden_state)) # one slot label per sub-token
        # pooler_output = tanh(W h_cls + b): the [CLS] state through BERT's pooler, pretrained
        # on next sentence prediction (as in HF's BertForSequenceClassification)
        intent = self.intent_out(self.dropout(outputs.pooler_output))
        return slots, intent # (B, L, n_slots), (B, n_intents)


class JointGPT2(nn.Module):
    """GPT2 decoder with a slot-tagging head and an intent head on the last real token."""

    def __init__(self, model_name, n_slots, n_intents, dropout=0.1):
        """
        Args:
            model_name: HuggingFace id of the pretrained GPT2 checkpoint
                (e.g. "openai-community/gpt2" or "openai-community/gpt2-medium").
            n_slots: number of slot labels.
            n_intents: number of intent labels.
            dropout: dropout probability applied before both output layers.
        """
        super().__init__()
        self.gpt2 = GPT2Model.from_pretrained(model_name)
        hidden_size = self.gpt2.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.slot_out = nn.Linear(hidden_size, n_slots)
        # GPT2 has no [CLS] token: with causal attention only the last real token has
        # seen the whole utterance
        self.intent_out = nn.Linear(hidden_size, n_intents)

    def forward(self, input_ids, attention_mask):
        """
        Args:
            input_ids: sub-token ids, shape (B, L), right-padded.
            attention_mask: 1 on real tokens, 0 on padding, shape (B, L).
        Returns:
            Tuple (slots, intent): per-token logits (B, L, n_slots), per-utterance logits (B, n_intents).
        """
        x = self.gpt2(input_ids, attention_mask=attention_mask).last_hidden_state
        x = self.dropout(x)
        slots = self.slot_out(x) # one slot label per sub-token

        # for sequence i in the batch, the vector of its last real token (right padding):
        # the last word, or the appended eos token (append_eos), as the CLS token of Part 2.A
        last_idx = attention_mask.sum(dim=1) - 1
        last_tokens = x[torch.arange(x.shape[0], device=x.device), last_idx]
        intent = self.intent_out(last_tokens)
        return slots, intent # (B, L, n_slots), (B, n_intents)
