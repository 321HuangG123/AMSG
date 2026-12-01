import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import BertTokenizer, BertModel

from model.blip_encoder import BlipMultimodalEncoder
from model.ita_itm_gate import UnifiedAlignmentGate

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LinearDropConnect(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, dropout=0.1):
        super().__init__(in_features, out_features, bias=bias)
        self.dropout = dropout
        self._weight = self.weight

    def sample_mask(self):
        if self.dropout == 0.0:
            self._weight = self.weight
        else:
            mask = self.weight.new_empty(self.weight.size(), dtype=torch.bool)
            mask.bernoulli_(self.dropout)
            self._weight = self.weight.masked_fill(mask, 0.0)

    def forward(self, inputs, sample_mask=False):
        if self.training:
            if sample_mask:
                self.sample_mask()
            return F.linear(inputs, self._weight, self.bias)
        return F.linear(inputs, self.weight * (1 - self.dropout), self.bias)


class MultiHeadAttention(nn.Module):
    def __init__(self, input_size, output_size, d_k, d_v, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_k
        self.d_v = d_v
        self.query_linear = nn.Linear(input_size, num_heads * d_k)
        self.key_linear = nn.Linear(input_size, num_heads * d_k)
        self.value_linear = nn.Linear(input_size, num_heads * d_v)
        self.final_linear = nn.Linear(num_heads * d_v, output_size)

    def scaled_dot_product_attention(self, query, key, value, mask=None):
        scores = torch.matmul(query, key.transpose(-2, -1))
        logits = scores * (1.0 / math.sqrt(key.size(-1)))
        if mask is not None:
            mask = mask.transpose(0, 1)
            mask = mask.unsqueeze(0).repeat(scores.size(0), 1, 1)
            mask = mask.unsqueeze(-1).repeat(1, 1, 1, scores.size(-1))
            if mask.size() != scores.size():
                raise ValueError("Attention mask and score shapes differ")
            logits = logits.masked_fill(mask == 0, float("-inf"))
        weights = F.softmax(logits, dim=-1)
        return torch.matmul(weights, value), weights

    def forward(self, query, key, value, mask=None):
        query = self.query_linear(query)
        key = self.key_linear(key)
        value = self.value_linear(value)
        query = query.view(query.size(0), -1, self.num_heads, self.d_k).transpose(0, 2)
        key = key.view(key.size(0), -1, self.num_heads, self.d_k).transpose(0, 2)
        value = value.view(value.size(0), -1, self.num_heads, self.d_v).transpose(0, 2)
        output, weights = self.scaled_dot_product_attention(query, key, value, mask)
        output = (
            output.transpose(0, 2).contiguous().view(value.size(2), value.size(1), -1)
        )
        return self.final_linear(output), weights


class GatedAttentionLayer(nn.Module):
    def __init__(self, input_size, hidden_size, num_attention_heads, dropout_rate=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(
            input_size, hidden_size, hidden_size, hidden_size, num_attention_heads
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, input_size),
            nn.Dropout(dropout_rate),
        )
        self.layer_norm1 = nn.LayerNorm(input_size)
        self.layer_norm2 = nn.LayerNorm(input_size)

    def forward(self, input_q, input_kv, sim_score=None):
        attention_output, _ = self.attention(input_q, input_kv, input_kv)
        if sim_score is not None:
            attention_output = torch.mul(sim_score, attention_output)
        attention_output = self.layer_norm1(input_kv + attention_output)
        return self.layer_norm2(attention_output + self.feed_forward(attention_output))


class MNERDecoder(nn.Module):
    def __init__(self, args, ner2idx):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.entity_types = ner2idx
        self.span_projection = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.entity_classifier = nn.Linear(self.hidden_size, len(ner2idx))
        self.elu = nn.ELU()
        self.global_projection = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, bilstm_states, fused_states, mask, token_pos=None):
        length, batch_size, _ = fused_states.size()
        global_features = torch.tanh(
            self.global_projection(torch.cat((bilstm_states, fused_states), dim=-1))
        )
        global_features = torch.max(global_features, dim=0)[0]
        global_features = global_features.unsqueeze(0).repeat(length, 1, 1)
        global_features = global_features.unsqueeze(0).repeat(length, 1, 1, 1)
        starts = fused_states.unsqueeze(1).repeat(1, length, 1, 1)
        ends = fused_states.unsqueeze(0).repeat(length, 1, 1, 1)
        scores = torch.cat((starts, ends, global_features), dim=-1)
        scores = self.layer_norm(self.span_projection(scores))
        scores = torch.sigmoid(self.entity_classifier(self.elu(self.dropout(scores))))
        upper_triangle = torch.triu(
            torch.ones(batch_size, length, length, device=mask.device)
        ).permute(1, 2, 0)
        span_mask = mask.unsqueeze(1).repeat(1, length, 1)
        span_mask = span_mask * mask.unsqueeze(0).repeat(length, 1, 1)
        span_mask = upper_triangle * span_mask
        if token_pos is not None:
            span_mask = (
                span_mask
                * token_pos.unsqueeze(1).repeat(1, length, 1)
                * token_pos.unsqueeze(0).repeat(length, 1, 1)
            )
        span_mask = span_mask.unsqueeze(-1).repeat(1, 1, 1, len(self.entity_types))
        return scores * span_mask


class MREDecoder(nn.Module):
    def __init__(self, args, rel2idx):
        super().__init__()
        self.hidden_size = args.hidden_size
        self.num_relation_types = len(rel2idx)
        self.pair_projection = nn.Linear(self.hidden_size * 3, self.hidden_size)
        self.relation_classifier = nn.Linear(self.hidden_size, self.num_relation_types)
        self.elu = nn.ELU()
        self.global_projection = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.layer_norm = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(args.dropout)

    def forward(self, bilstm_states, fused_states, mask, token_pos=None):
        length = fused_states.size(0)
        global_features = torch.tanh(
            self.global_projection(torch.cat((bilstm_states, fused_states), dim=-1))
        )
        global_features = torch.max(global_features, dim=0)[0]
        global_features = global_features.unsqueeze(0).repeat(length, 1, 1)
        global_features = global_features.unsqueeze(0).repeat(length, 1, 1, 1)
        heads = fused_states.unsqueeze(1).repeat(1, length, 1, 1)
        tails = fused_states.unsqueeze(0).repeat(length, 1, 1, 1)
        scores = torch.cat((heads, tails, global_features), dim=-1)
        scores = self.layer_norm(self.pair_projection(scores))
        scores = torch.sigmoid(self.relation_classifier(self.elu(self.dropout(scores))))
        mask = mask.unsqueeze(-1).repeat(1, 1, self.num_relation_types)
        pair_mask = mask.unsqueeze(1).repeat(1, length, 1, 1) * mask.unsqueeze(
            0
        ).repeat(length, 1, 1, 1)
        return scores * pair_mask


class AMSG(nn.Module):

    def __init__(self, args, input_size, ner2idx, rel2idx):
        super().__init__()
        self.args = args

        self.mner_decoder = MNERDecoder(args, ner2idx)
        self.mre_decoder = MREDecoder(args, rel2idx)
        self.dropout = nn.Dropout(args.dropout)

        self.blip_encoder = BlipMultimodalEncoder.from_args(args)

        self.blip_projection = LinearDropConnect(
            input_size, args.hidden_size * 2, bias=True, dropout=args.dropconnect
        )
        self.text_projection = LinearDropConnect(
            input_size, args.hidden_size * 3, bias=True, dropout=args.dropconnect
        )

        self.mner_text_attention = GatedAttentionLayer(
            args.hidden_size, args.hidden_size, 12
        )
        self.mre_text_attention = GatedAttentionLayer(
            args.hidden_size, args.hidden_size, 12
        )

        self.mner_gated_cross_attention = GatedAttentionLayer(
            args.hidden_size, args.hidden_size, 12
        )
        self.mre_gated_cross_attention = GatedAttentionLayer(
            args.hidden_size, args.hidden_size, 12
        )

        self.mner_bilstm = nn.LSTM(
            args.hidden_size, args.hidden_size, 2, bidirectional=True
        )
        self.mre_bilstm = nn.LSTM(
            args.hidden_size, args.hidden_size, 2, bidirectional=True
        )

        self.bert_tokenizer = BertTokenizer.from_pretrained(
            args.bert_local_path, never_split=["<s>", "</s>", "<o>", "</o>"]
        )
        self.bert_encoder = BertModel.from_pretrained(args.bert_local_path)

        self.uag = UnifiedAlignmentGate(
            pretrained="openai/clip-vit-base-patch32",
            d_align=512,
            tau=0.07,
            lambda_ita=0.1,
            lambda_itm=0.05,
            init_alpha=1.0,
            init_beta=1.0,
            init_gamma=1.0,
            freeze_clip=True,
        )
        self._last_aux_loss = None

        self.mner_bilstm_projection = LinearDropConnect(
            2 * args.hidden_size,
            args.hidden_size,
            bias=True,
            dropout=args.dropconnect,
        )
        self.mre_bilstm_projection = LinearDropConnect(
            2 * args.hidden_size,
            args.hidden_size,
            bias=True,
            dropout=args.dropconnect,
        )

    def forward(self, x, images, sents, sim_score, mask, token_pos=None):
        inputs = self.bert_tokenizer(
            x, return_tensors="pt", padding="longest", is_split_into_words=True
        ).to(device)
        h_t = self.bert_encoder(**inputs)[0]

        h_it = self.blip_encoder(images, sents)
        h_it = torch.tanh(self.blip_projection(h_it))
        i_1, i_2 = h_it.chunk(2, -1)

        i_1 = torch.max(i_1, dim=1)[0]
        i_2 = torch.max(i_2, dim=1)[0]

        initial_state = i_1.unsqueeze(0).repeat(4, 1, 1)
        visual_query = i_2.unsqueeze(0).repeat(h_t.size(1), 1, 1)

        h_t = h_t.transpose(0, 1)
        if self.training:
            h_t = self.dropout(h_t)

        text_features = self.text_projection(h_t)
        t_1, t_2, t_3 = text_features.chunk(3, -1)

        h_mner, _ = self.mner_bilstm(t_1, (initial_state, initial_state))
        h_mre, _ = self.mre_bilstm(t_1, (initial_state, initial_state))
        h_mner = self.mner_bilstm_projection(h_mner)
        h_mre = self.mre_bilstm_projection(h_mre)

        gate, auxiliary = self.uag(sents, images, sim_blip=sim_score)
        self._last_aux_loss = auxiliary["aux_loss"]
        gate = gate.view(1, -1, 1)

        fused_mner = self.mner_gated_cross_attention(
            visual_query, self.mner_text_attention(h_mner, t_2), gate
        )
        fused_mre = self.mre_gated_cross_attention(
            visual_query, self.mre_text_attention(h_mre, t_3), gate
        )

        if token_pos is not None:
            token_pos = token_pos.transpose(0, 1)

        ner_score = self.mner_decoder(h_mner, fused_mner, mask, token_pos)
        re_score = self.mre_decoder(h_mre, fused_mre, mask, token_pos)

        return ner_score, re_score


