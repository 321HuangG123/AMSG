import json
import os

import torch


def load_json(path, name):
    with open(os.path.join(path, name), "r") as stream:
        return json.load(stream)


def load_jsonl(path, name):
    with open(os.path.join(path, name), "r") as stream:
        return [json.loads(line) for line in stream]


def build_entity_labels(entities, sequence_length, entity_to_index):
    labels = torch.zeros(
        sequence_length, sequence_length, len(entity_to_index), dtype=torch.float32
    )
    for index in range(0, len(entities), 3):
        start, end, entity_type = entities[index:index + 3]
        labels[start, end, entity_to_index[entity_type]] = 1
    return labels


def build_relation_labels(relations, sequence_length, relation_to_index):
    labels = torch.zeros(
        sequence_length, sequence_length, len(relation_to_index), dtype=torch.float32
    )
    for index in range(0, len(relations), 3):
        subject, obj, relation_type = relations[index:index + 3]
        labels[subject, obj, relation_to_index[relation_type]] = 1
    return labels


def build_relation_target(relation_type, relation_to_index):
    labels = torch.zeros(len(relation_to_index), dtype=torch.float32)
    labels[relation_to_index[relation_type]] = 1
    return labels


def mask_to_tensor(len_list, batch_size):
    mask = torch.zeros(max(len_list), batch_size, dtype=torch.long)
    for index, length in enumerate(len_list):
        mask[:length, index] = 1
    return mask


def sent_to_tensor(len_list, batch_size, sent_list):
    tokens = torch.zeros(max(len_list), batch_size, dtype=torch.long)
    for index, length in enumerate(len_list):
        tokens[:length, index] = torch.tensor(sent_list[index], dtype=torch.long)
    return tokens


class BatchCollator:
    def __init__(self, ner2idx, rel2idx, ifpos=False):
        self.ner2idx = ner2idx
        self.rel2idx = rel2idx
        self.ifpos = ifpos

    def __call__(self, data):
        words = [item[0] for item in data]
        entity_labels = [item[1] for item in data]
        relation_labels = [item[2] for item in data]
        token_lengths = [item[3] for item in data]
        similarity_scores = [item[4] for item in data]
        images = torch.cat([item[5] for item in data], dim=0)
        sentences = [item[6] for item in data]
        sequence_length = max(token_lengths)
        batch_size = len(data)

        if entity_labels[0] is not None:
            entity_labels = torch.stack(
                [
                    build_entity_labels(labels, sequence_length, self.ner2idx)
                    for labels in entity_labels
                ],
                dim=2,
            )
        if relation_labels[0] is not None:
            relation_labels = torch.stack(
                [
                    build_relation_labels(labels, sequence_length, self.rel2idx)
                    for labels in relation_labels
                ],
                dim=2,
            )

        mask = mask_to_tensor(token_lengths, batch_size)
        token_positions = None
        if self.ifpos:
            token_positions = torch.zeros(
                batch_size, sequence_length, dtype=torch.long
            )
            for index, length in enumerate(token_lengths):
                token_positions[index, 1:length - 1] = torch.tensor(
                    data[index][7], dtype=torch.long
                )

        return [
            words,
            similarity_scores,
            entity_labels,
            relation_labels,
            mask,
            images,
            sentences,
            token_positions,
        ]


class ResultsWriter:
    def __init__(self, filename, header=None):
        self.filename = filename
        if os.path.exists(filename):
            os.remove(filename)
        if header is not None:
            with open(filename, "w") as stream:
                print(header, file=stream)

    def save(self, info):
        with open(self.filename, "a") as stream:
            print(info, file=stream)


def map_to_idx(text, word2idx):
    return [word2idx.get(token, 1) for token in text]


def is_overlap(ent1, ent2):
    return not (ent1[1] < ent2[0] or ent2[1] < ent1[0])


def gen_ner_labels(ner_list, l, ner2idx):
    return build_entity_labels(ner_list, l, ner2idx)


def gen_rc_labels(rc_list, l, rel2idx):
    return build_relation_labels(rc_list, l, rel2idx)


def gen_r_labels(r, rel2idx):
    return build_relation_target(r, rel2idx)


json_load = load_json
json_loads = load_jsonl
collater = BatchCollator
save_results = ResultsWriter

