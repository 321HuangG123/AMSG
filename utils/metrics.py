import torch
from torch import nn


class MicroMetrics:
    def __init__(self, rel2idx, ner2idx):
        self.rel2idx = rel2idx
        self.ner2idx = ner2idx

    def get_right_entity_pair(self, ner_pred, ner_label):
        correct_entities = (ner_label * ner_pred).sum(dim=1).sum(dim=-1)
        correct_entities = torch.where(
            correct_entities > 0,
            torch.ones_like(correct_entities),
            torch.zeros_like(correct_entities),
        )
        sequence_length = ner_label.size(0)
        subjects = correct_entities.unsqueeze(0).repeat(sequence_length, 1, 1)
        objects = correct_entities.unsqueeze(1).repeat(1, sequence_length, 1)
        return subjects * objects

    def get_trip_pred(self, ner_pred, re_pred):
        entity_mask = ner_pred.sum(dim=1).float().sum(dim=-1).float()
        entity_mask = torch.where(
            entity_mask > 0,
            torch.ones_like(entity_mask),
            torch.zeros_like(entity_mask),
        )
        sequence_length = entity_mask.size(0)
        subjects = entity_mask.unsqueeze(0).repeat(sequence_length, 1, 1)
        objects = entity_mask.unsqueeze(1).repeat(1, sequence_length, 1)
        pair_mask = (subjects * objects).unsqueeze(-1)
        pair_mask = pair_mask.repeat(1, 1, 1, len(self.rel2idx))
        return re_pred * pair_mask

    def count_num(self, ner_pred, ner_label, re_pred, re_label):
        entity_prediction = torch.where(
            ner_pred >= 0.5, torch.ones_like(ner_pred), torch.zeros_like(ner_pred)
        )
        relation_prediction = torch.where(
            re_pred >= 0.5, torch.ones_like(re_pred), torch.zeros_like(re_pred)
        )
        gold_count = re_label.sum().item()
        relation_prediction = self.get_trip_pred(
            entity_prediction, relation_prediction
        )
        predicted_count = relation_prediction.sum().item()

        correct_relations = relation_prediction + re_label
        correct_relations = torch.where(
            correct_relations == 2,
            torch.ones_like(correct_relations),
            torch.zeros_like(correct_relations),
        )
        entity_pair_mask = self.get_right_entity_pair(entity_prediction, ner_label)
        entity_pair_mask = entity_pair_mask.unsqueeze(-1).repeat(
            1, 1, 1, re_label.size(-1)
        )
        correct_count = (correct_relations * entity_pair_mask).sum().item()
        return [predicted_count, gold_count, correct_count]

    def count_ner_num(self, ner_pred, ner_label):
        prediction = torch.where(
            ner_pred >= 0.5, torch.ones_like(ner_pred), torch.zeros_like(ner_pred)
        )
        return [
            prediction.sum().item(),
            ner_label.sum().item(),
            (prediction * ner_label).sum().item(),
        ]

    def count_re_num(self, re_pred, re_label):
        predicted_indices = re_pred.argmax(dim=-1)
        predicted_count = 0
        gold_count = 0
        correct_count = 0
        for index in range(len(re_label)):
            gold = re_label[index]
            prediction = predicted_indices[index]
            if gold == prediction and gold != 0:
                correct_count += 1
            if gold != 0:
                gold_count += 1
            if prediction != 0:
                predicted_count += 1
        return [predicted_count, gold_count, correct_count]

    def _pool_re_logits(self, re_pred):
        logits = re_pred
        while logits.dim() > 2:
            logits = logits.max(dim=0).values
        return logits

    def count_mre_num(self, re_pred, re_label):
        logits = self._pool_re_logits(re_pred)
        if re_label.dim() == 2:
            gold_indices = re_label.argmax(dim=-1)
        else:
            gold_indices = re_label.long()
        predicted_indices = logits.argmax(dim=-1)
        correct_count = (predicted_indices == gold_indices).sum().item()
        batch_size = gold_indices.size(0)
        return batch_size, batch_size, correct_count


class MacroMetrics(MicroMetrics):
    def get_trip_pred(self, ner_pred, re_pred):
        entity_mask = ner_pred.sum(dim=1).float().sum(dim=-1).float()
        entity_mask = torch.where(
            entity_mask > 0,
            torch.ones_like(entity_mask),
            torch.zeros_like(entity_mask),
        )
        sequence_length = entity_mask.size(0)
        subjects = entity_mask.unsqueeze(0).repeat(sequence_length, 1, 1)
        objects = entity_mask.unsqueeze(1).repeat(1, sequence_length, 1)
        return re_pred * subjects * objects

    def count_num(self, ner_pred, ner_label, re_pred, re_label):
        entity_prediction = torch.where(
            ner_pred >= 0.5, torch.ones_like(ner_pred), torch.zeros_like(ner_pred)
        )
        relation_prediction = torch.where(
            re_pred >= 0.5, torch.ones_like(re_pred), torch.zeros_like(re_pred)
        )
        counts = []
        for relation_index in range(len(self.rel2idx)):
            gold = re_label[:, :, :, relation_index]
            prediction = self.get_trip_pred(
                entity_prediction, relation_prediction[:, :, :, relation_index]
            )
            correct = prediction + gold
            correct = torch.where(
                correct == 2, torch.ones_like(correct), torch.zeros_like(correct)
            )
            entity_pair_mask = self.get_right_entity_pair(
                entity_prediction, ner_label
            )
            counts.extend(
                [
                    prediction.sum().item(),
                    gold.sum().item(),
                    (correct * entity_pair_mask).sum().item(),
                ]
            )
        return counts

    def count_ner_num(self, ner_pred, ner_label):
        prediction = torch.where(
            ner_pred >= 0.5, torch.ones_like(ner_pred), torch.zeros_like(ner_pred)
        )
        counts = []
        for entity_index in range(len(self.ner2idx)):
            predicted = prediction[:, :, :, entity_index]
            gold = ner_label[:, :, :, entity_index]
            counts.extend(
                [
                    predicted.sum().item(),
                    gold.sum().item(),
                    (predicted * gold).sum().item(),
                ]
            )
        return counts


def compute_f1(num):
    results = {"p": 0, "r": 0, "f": 0}
    type_count = len(num) / 3
    for index in range(0, len(num), 3):
        predicted, gold, correct = num[index:index + 3]
        precision = float(correct) / predicted if predicted else 0
        recall = float(correct) / gold if gold else 0
        score = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0
        )
        results["p"] += precision
        results["r"] += recall
        results["f"] += score
    return {key: value / type_count for key, value in results.items()}


class ExtractionLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_ner = nn.BCELoss(reduction="sum")
        self.loss_re = nn.BCELoss(reduction="sum")
        self.loss_re_ = nn.CrossEntropyLoss(reduction="sum")

    def _pool_re_logits(self, re_pred):
        logits = re_pred
        while logits.dim() > 2:
            logits = logits.max(dim=0).values
        return logits

    def forward(self, ner_pred, ner_label, re_pred, re_label):
        if ner_label[0] is None:
            return self.loss_re_(re_pred, re_label) / re_pred.size(1)
        sequence_length = ner_pred.size(1)
        entity_loss = self.loss_ner(ner_pred, ner_label) / sequence_length
        if re_label[0] is None:
            return entity_loss
        relation_loss = self.loss_re(re_pred, re_label) / sequence_length
        return entity_loss + relation_loss


micro = MicroMetrics
macro = MacroMetrics
f1 = compute_f1
loss = ExtractionLoss
