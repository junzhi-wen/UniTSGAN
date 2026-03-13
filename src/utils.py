import json
import logging
import os
from copy import deepcopy
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter

from models import LSTMClassifier


def setup_device(gpu):
    if gpu is not None:
        return torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GANLogger:
    def __init__(self, config, data_dir):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = os.path.join(config["output_dir"], f"{config['log_name']}_{self.timestamp}")
        self.model_dir = os.path.join(self.log_dir, "best_models")
        os.makedirs(self.model_dir, exist_ok=True)

        self.logger = logging.getLogger(f"clean_pretsgan_{self.timestamp}")
        self.logger.setLevel(logging.INFO)
        handler = logging.FileHandler(os.path.join(self.log_dir, "training.log"))
        handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger.handlers.clear()
        self.logger.addHandler(handler)

        self.writer = SummaryWriter(self.log_dir)
        with open(os.path.join(self.log_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
        self.logger.info(f"Dataset: {os.path.basename(os.path.normpath(data_dir))}")

    def log_model(self, model, name):
        total_params = sum(parameter.numel() for parameter in model.parameters())
        trainable_params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        self.logger.info(f"{name} Architecture:\n{model}")
        self.logger.info(f"{name} Parameters: total={total_params}, trainable={trainable_params}")

    def log_epoch(self, epoch, g_loss, d_loss):
        self.logger.info(f"Epoch {epoch}: G Loss = {g_loss:.4f}, D Loss = {d_loss:.4f}")
        self.writer.add_scalar("Loss/Generator", g_loss, epoch)
        self.writer.add_scalar("Loss/Discriminator", d_loss, epoch)

    def log_pretrain(self, epoch, loss):
        self.logger.info(f"Pretrain Epoch {epoch}: reconstruction loss = {loss:.4f}")
        self.writer.add_scalar("Loss/PretrainGenerator", loss, epoch)

    def save_model(self, model, name):
        torch.save(model.state_dict(), os.path.join(self.model_dir, f"{name}.pth"))


class Result:
    def __init__(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        self.tn, self.fp, self.fn, self.tp = cm.ravel()
        tpr_den = self.tp + self.fn
        fpr_den = self.fp + self.tn
        self.tss = (self.tp / tpr_den if tpr_den else 0.0) - (self.fp / fpr_den if fpr_den else 0.0)
        denom = (self.tp + self.fn) * (self.fn + self.tn) + (self.tn + self.fp) * (self.fp + self.tp)
        self.hss2 = (2 * (self.tp * self.tn - self.fp * self.fn) / denom) if denom else 0.0
        self.dtp = normalized_dtp(self.tss, self.hss2)


def normalized_dtp(tss, hss2):
    return 1 - np.sqrt((1 - tss) ** 2 + (1 - hss2) ** 2) / (2 * np.sqrt(2))


def load_model(model, model_path, change_output=False):
    checkpoint = torch.load(model_path, map_location="cpu")
    if "state_dict" in checkpoint:
        state_dict = deepcopy(checkpoint["state_dict"])
    else:
        state_dict = deepcopy(checkpoint)
    if change_output:
        for key in list(state_dict.keys()):
            if key.startswith("output_layer"):
                state_dict.pop(key)
    model.load_state_dict(state_dict, strict=False)
    return model


def discriminator_clf_loss(discriminator, data_loader, criterion, device):
    total_loss = 0.0
    for xb, yb in data_loader:
        xb = xb.to(device)
        yb = yb.to(device).float().view(-1, 1)
        _, logits = discriminator(xb)
        total_loss += criterion(logits, yb)
    return total_loss / max(1, len(data_loader))


def evaluate_discriminator(discriminator, test_loader, device):
    discriminator.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            _, logits = discriminator(xb)
            preds = (torch.sigmoid(logits) >= 0.5).long().view(-1)
            predictions.extend(preds.cpu().numpy())
            targets.extend(yb.numpy())
    return Result(np.asarray(targets), np.asarray(predictions))


def evaluate_binary_classifier(model, x_test, y_test, device, batch_size):
    model.eval()
    logits_list = []
    with torch.no_grad():
        for start in range(0, len(x_test), batch_size):
            batch = torch.tensor(x_test[start : start + batch_size], dtype=torch.float32, device=device)
            logits_list.append(model(batch))
    logits = torch.cat(logits_list, dim=0)
    probs = torch.sigmoid(logits).view(-1).cpu().numpy()
    preds = (probs >= 0.5).astype(np.int64)
    return Result(y_test, preds)


def evaluate_generator(
    generator,
    train_majority,
    train_minority_count,
    test_sets,
    normalizer,
    cfg,
    device,
):
    with torch.no_grad():
        synthetic_minority = generator.generate(train_minority_count, device=device).cpu().numpy()
    synthetic_minority = normalizer.denormalize(synthetic_minority)
    x_train = np.concatenate([train_majority, synthetic_minority], axis=0)
    y_train = np.concatenate([
        np.zeros(len(train_majority), dtype=np.int64),
        np.ones(len(synthetic_minority), dtype=np.int64),
    ])

    train_norm = normalizer.normalize(x_train.copy())
    train_ds = TensorDataset(
        torch.tensor(train_norm, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=cfg["eval_batch_size"], shuffle=True)

    evaluator = LSTMClassifier(
        input_size=x_train.shape[2],
        hidden_size=cfg["eval_hidden_size"],
        num_layers=cfg["eval_num_layers"],
    ).to(device)
    optimizer = torch.optim.Adam(evaluator.parameters(), lr=cfg["eval_lr"])
    criterion = torch.nn.BCEWithLogitsLoss()

    best_avg = float("-inf")
    best_results = {}
    best_epoch = -1

    for epoch in range(cfg["eval_epochs"]):
        evaluator.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device).view(-1, 1)
            optimizer.zero_grad()
            logits = evaluator(xb)
            loss = criterion(logits, yb)
            l1 = sum(parameter.abs().sum() for parameter in evaluator.parameters())
            l2 = sum(parameter.pow(2).sum() for parameter in evaluator.parameters())
            loss = loss + cfg["eval_lambda_l1"] * l1 + cfg["eval_lambda_l2"] * l2
            loss.backward()
            optimizer.step()

        if (epoch + 1) % cfg["eval_interval"] != 0:
            continue

        results = {}
        avg_dtp = 0.0
        for pattern, payload in test_sets.items():
            x_test = normalizer.normalize(payload["data"].copy())
            result = evaluate_binary_classifier(
                evaluator,
                x_test,
                payload["labels"],
                device,
                cfg["eval_batch_size"],
            )
            results[pattern] = {"TSS": result.tss, "HSS2": result.hss2, "DtP": result.dtp}
            avg_dtp += result.dtp

        avg_dtp /= max(1, len(test_sets))
        if avg_dtp > best_avg:
            best_avg = avg_dtp
            best_results = results
            best_epoch = epoch + 1

    return best_results, best_epoch, best_avg


def append_results(result_file, rows):
    csv_file = f"{result_file}.csv"
    columns = ["Time", "Model", "Dataset", "Epochs", "Best Epoch", "Test Pattern", "TSS", "HSS2", "DtP", "Avg DtP"]
    try:
        frame = pd.read_csv(csv_file)
    except FileNotFoundError:
        frame = pd.DataFrame(columns=columns)
    for row in rows:
        frame.loc[len(frame)] = row
    frame.to_csv(csv_file, index=False)
