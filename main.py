import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

from utils.helper import ResultsWriter
from utils.metrics import ExtractionLoss, MacroMetrics, MicroMetrics, compute_f1


logger = logging.getLogger(__name__)


class WarmUpCosineAnnealingLR(LambdaLR):
    def __init__(
        self, optimizer, warmup_epochs, total_epochs, eta_min=0.001, last_epoch=-1
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        super().__init__(optimizer, self.lr_lambda, last_epoch)

    def lr_lambda(self, current_epoch):
        if current_epoch < self.warmup_epochs:
            return float(current_epoch) / float(max(1, self.warmup_epochs))
        progress = (current_epoch - self.warmup_epochs) / float(
            max(1, self.total_epochs - self.warmup_epochs)
        )
        return self.eta_min + 0.5 * (
            1.0 + torch.cos(torch.tensor(progress * 3.141592653589793))
        ) * (1.0 - self.eta_min)


def build_parser():
    parser = argparse.ArgumentParser(description="Train and evaluate AMSG.")
    parser.add_argument("--data", default="JMERE", required=True)
    parser.add_argument("--epoch", default=50, type=int)
    parser.add_argument("--hidden_size", default=300, type=int)
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--eval_batch_size", default=16, type=int)
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--do_eval", action="store_true")
    parser.add_argument("--bert_local_path", default="bert-base-cased")
    parser.add_argument(
        "--blip_local_path",
        default="Salesforce/blip-itm-base-coco",
        help="Hugging Face BLIP model ID or save_pretrained directory.",
    )
    parser.add_argument(
        "--blip-model-name-or-path", "--blip_model_name_or_path", default=None
    )
    parser.add_argument(
        "--blip-max-length", "--blip_max_length", default=512, type=int
    )
    parser.add_argument("--blip-revision", "--blip_revision", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--Blip", default="retrieval")
    parser.add_argument("--eval_metric", default="micro", choices=("micro", "macro"))
    parser.add_argument("--sim_mode", default="itc", choices=("itc", "itm"))
    parser.add_argument("--lr", default=3e-5, type=float)
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--linear_warmup_rate", default=0.0, type=float)
    parser.add_argument("--seed", default=2023, type=int)
    parser.add_argument("--img_size", default=384, type=int)
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--dropconnect", default=0.1, type=float)
    parser.add_argument("--steps", default=100, type=int)
    parser.add_argument("--output_file", default="jmere", required=True)
    parser.add_argument("--clip", default=0.25, type=float)
    return parser


def seed_everything(seed=2021):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_metric(args, ner2idx, rel2idx):
    metric_class = MicroMetrics if args.eval_metric == "micro" else MacroMetrics
    return metric_class(rel2idx, ner2idx)


def empty_counts(metric):
    relation_types = len(metric.rel2idx) if isinstance(metric, MacroMetrics) else 1
    entity_types = len(metric.ner2idx) if isinstance(metric, MacroMetrics) else 1
    return [0, 0, 0] * relation_types, [0, 0, 0] * entity_types


def accumulate_counts(
    metric, entity_prediction, entity_labels, relation_prediction, relation_labels,
    relation_counts, entity_counts,
):
    has_entities = isinstance(entity_labels, torch.Tensor)
    has_relations = isinstance(relation_labels, torch.Tensor)
    if has_entities:
        counts = metric.count_ner_num(entity_prediction, entity_labels)
        for index, value in enumerate(counts):
            entity_counts[index] += value
    if has_entities and has_relations:
        counts = metric.count_num(
            entity_prediction, entity_labels, relation_prediction, relation_labels
        )
    elif has_relations:
        counts = metric.count_re_num(relation_prediction, relation_labels)
    else:
        return
    for index, value in enumerate(counts):
        relation_counts[index] += value


def forward_batch(model, batch, criterion, device):
    words, scores, entity_labels, relation_labels, mask, images, sentences = batch[:7]
    similarity_scores = torch.Tensor(scores).unsqueeze(1).to(device)
    if isinstance(entity_labels, torch.Tensor):
        entity_labels = entity_labels.to(device)
    if isinstance(relation_labels, torch.Tensor):
        relation_labels = relation_labels.to(device)
    entity_prediction, relation_prediction = model(
        words, images.to(device), sentences, similarity_scores, mask.to(device), None
    )
    extraction_loss = criterion(
        entity_prediction, entity_labels, relation_prediction, relation_labels
    )
    return (
        entity_prediction, entity_labels, relation_prediction, relation_labels,
        extraction_loss,
    )


def log_results(split_name, mean_loss, entity_result, relation_result):
    logger.info("------ %s Results ------", split_name)
    logger.info("loss : %.4f", mean_loss)
    logger.info(
        "entity: p=%.4f, r=%.4f, f=%.4f",
        entity_result["p"], entity_result["r"], entity_result["f"],
    )
    logger.info(
        "triple: p=%.4f, r=%.4f, f=%.4f",
        relation_result["p"], relation_result["r"], relation_result["f"],
    )


def train_epoch(model, batches, optimizer, criterion, metric, device, args, epoch):
    relation_counts, entity_counts = empty_counts(metric)
    total_loss = 0.0
    steps = 0
    for steps, batch in enumerate(tqdm(batches), start=1):
        optimizer.zero_grad()
        entity_pred, entity_labels, relation_pred, relation_labels, batch_loss = (
            forward_batch(model, batch, criterion, device)
        )
        if model._last_aux_loss is not None:
            batch_loss = batch_loss + model._last_aux_loss
        batch_loss.backward()
        total_loss += batch_loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip)
        optimizer.step()
        accumulate_counts(
            metric, entity_pred, entity_labels, relation_pred, relation_labels,
            relation_counts, entity_counts,
        )
        if steps % args.steps == 0:
            logger.info(
                "Epoch: %d, step: %d / %d, loss = %.4f, lr=%.8f",
                epoch, steps, len(batches), total_loss / steps,
                optimizer.param_groups[0]["lr"],
            )
    if steps == 0:
        raise ValueError("The training loader contains no batches.")
    relation_result = compute_f1(relation_counts)
    entity_result = compute_f1(entity_counts)
    mean_loss = total_loss / steps
    log_results("Training Set", mean_loss, entity_result, relation_result)
    return relation_result, entity_result, mean_loss


@torch.no_grad()
def evaluate(model, batches, criterion, metric, device, split_name):
    relation_counts, entity_counts = empty_counts(metric)
    total_loss = 0.0
    steps = 0
    for steps, batch in enumerate(batches, start=1):
        entity_pred, entity_labels, relation_pred, relation_labels, batch_loss = (
            forward_batch(model, batch, criterion, device)
        )
        total_loss += batch_loss.item()
        accumulate_counts(
            metric, entity_pred, entity_labels, relation_pred, relation_labels,
            relation_counts, entity_counts,
        )
    if steps == 0:
        raise ValueError("The {} loader contains no batches.".format(split_name))
    relation_result = compute_f1(relation_counts)
    entity_result = compute_f1(entity_counts)
    mean_loss = total_loss / steps
    log_results(split_name, mean_loss, entity_result, relation_result)
    return relation_result, entity_result, mean_loss


def train(
    model, train_batches, dev_batches, test_batches, device, args, ner2idx, rel2idx
):
    output_dir = Path("save") / args.output_file
    saved_results = ResultsWriter(
        output_dir / (args.output_file + ".txt"),
        header=(
            "# epoch \t train_loss \t  dev_loss \t test_loss"
            " \t dev_ner \t dev_rel \t test_ner \t test_rel"
        ),
    )
    optimizer = optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = WarmUpCosineAnnealingLR(
        optimizer, warmup_epochs=5, total_epochs=args.epoch, eta_min=1e-5
    )
    metric = build_metric(args, ner2idx, rel2idx)
    criterion = ExtractionLoss()
    best_score = 0
    best_relation = None
    best_entity = None

    for epoch in range(args.epoch):
        model.train()
        scheduler.step()
        _, _, train_loss = train_epoch(
            model, train_batches, optimizer, criterion, metric, device, args, epoch
        )
        if not args.do_eval:
            continue
        model.eval()
        dev_relation, dev_entity, dev_loss = evaluate(
            model, dev_batches, criterion, metric, device, "dev"
        )
        test_relation, test_entity, test_loss = evaluate(
            model, test_batches, criterion, metric, device, "test"
        )
        validation_score = dev_relation["f"] + dev_entity["f"]
        if epoch == 0 or validation_score > best_score:
            best_score = validation_score
            best_relation = test_relation
            best_entity = test_entity
            torch.save(
                model.state_dict(), output_dir / (args.output_file + ".pt")
            )
            logger.info("Best validation checkpoint saved.")
        if epoch == args.epoch - 1:
            torch.save(model.state_dict(), output_dir / "final.pt")
            logger.info("Final checkpoint saved.")
        saved_results.save(
            "{} \t {:.4f} \t {:.4f} \t {:.4f} \t {:.4f} \t {:.4f}"
            " \t {:.4f} \t {:.4f}".format(
                epoch, train_loss, dev_loss, test_loss, dev_entity["f"],
                dev_relation["f"], test_entity["f"], test_relation["f"],
            )
        )

    if best_entity is not None:
        saved_results.save(
            "best test result ner-p: {:.4f} \t ner-r: {:.4f} \t ner-f: {:.4f}"
            " \t re-p: {:.4f} \t re-r: {:.4f} \t re-f: {:.4f} ".format(
                best_entity["p"], best_entity["r"], best_entity["f"],
                best_relation["p"], best_relation["r"], best_relation["f"],
            )
        )
    elif not args.do_eval:
        torch.save(model.state_dict(), output_dir / "final.pt")
        logger.info("Final checkpoint saved without validation.")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.do_train and not args.do_eval:
        parser.error("Specify --do_train, --do_eval, or both.")
    if args.epoch < 1 or args.steps < 1:
        parser.error("--epoch and --steps must be positive.")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)

    output_dir = Path("save") / args.output_file
    checkpoint_path = output_dir / (args.output_file + ".pt")
    if not args.do_train and not checkpoint_path.is_file():
        parser.error("Evaluation checkpoint not found: {}".format(checkpoint_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    log_path = output_dir / (
        args.output_file + (".log" if args.do_train else ".eval.log")
    )
    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    )
    logger.addHandler(file_handler)
    try:
        logger.info(sys.argv if argv is None else argv)
        logger.info(args)
        with open(Path("datasets") / args.data / "ner2idx.json", "r") as stream:
            ner2idx = json.load(stream)
        with open(Path("datasets") / args.data / "rel2idx.json", "r") as stream:
            rel2idx = json.load(stream)

        from dataloader.dataloader import dataloader
        from model.amsg import AMSG

        train_batches, test_batches, dev_batches = dataloader(args, ner2idx, rel2idx)
        model = AMSG(args, 768, ner2idx, rel2idx).to(device)
        if args.do_train:
            train(
                model, train_batches, dev_batches, test_batches,
                device, args, ner2idx, rel2idx,
            )
        else:
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            model.eval()
            metric = build_metric(args, ner2idx, rel2idx)
            criterion = ExtractionLoss()
            evaluate(model, dev_batches, criterion, metric, device, "dev")
            evaluate(model, test_batches, criterion, metric, device, "test")
    finally:
        logger.removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
