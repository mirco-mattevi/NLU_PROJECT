# Joint intent classification and slot filling on top of pretrained GPT2 and BERT.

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
        # TODO (exercise 2.B):
        #   outputs = self.bert(input_ids, attention_mask=attention_mask)
        #   slots = self.slot_out(self.dropout(outputs.last_hidden_state))
        #   intent = self.intent_out(self.dropout(outputs.pooler_output))
        raise NotImplementedError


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
        # TODO (exercise 2.B):
        #   x = self.dropout(self.gpt2(input_ids, attention_mask=attention_mask).last_hidden_state)
        #   slots = self.slot_out(x)
        #   last_idx = attention_mask.sum(dim=1) - 1  # last real token (right padding)
        #   intent = self.intent_out(x[torch.arange(B), last_idx])
        raise NotImplementedError
