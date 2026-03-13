import os
import random
import time

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from data_utils import (
    ArrayDataset,
    LabelSplitter,
    NumpyNormalizer,
    TSFileReader,
    balance_binary_classes_by_oversampling,
    balance_binary_classes_by_undersampling,
    binarize_labels,
)
from models import Generator, TwoOutputDiscriminator
from options import Options
from utils import (
    GANLogger,
    append_results,
    discriminator_clf_loss,
    evaluate_discriminator,
    evaluate_generator,
    load_model,
    setup_device,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_training_bundle(cfg):
    reader = TSFileReader(cfg["data_dir"], pattern=cfg["train_pattern"])
    normalizer = NumpyNormalizer()
    normalized_data = normalizer.normalize(reader.data.copy())
    binary_labels = binarize_labels(reader.labels, cfg["minority_class"])
    splitter = LabelSplitter(reader.labels, cfg["minority_class"])

    minority_data = normalized_data[splitter.minority_indices]
    majority_data = normalized_data[splitter.majority_indices]

    batch_size = min(cfg["batch_size"], max(1, len(binary_labels) // 5))
    minority_loader = DataLoader(ArrayDataset(minority_data), batch_size=batch_size, shuffle=True)

    return {
        "reader": reader,
        "normalizer": normalizer,
        "normalized_data": normalized_data,
        "binary_labels": binary_labels,
        "minority_data": minority_data,
        "majority_data": majority_data,
        "majority_tensor": torch.tensor(majority_data, dtype=torch.float32),
        "minority_loader": minority_loader,
    }


def load_test_sets(cfg, normalizer):
    test_sets = {}
    for pattern in cfg["test_pattern"]:
        reader = TSFileReader(cfg["data_dir"], pattern=pattern)
        labels = binarize_labels(reader.labels, cfg["minority_class"])
        data = reader.data.copy()
        dataset = ArrayDataset(normalizer.normalize(reader.data.copy()), labels)
        loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False)
        test_sets[pattern] = {"data": data, "labels": labels, "loader": loader}
    return test_sets


def build_models(cfg, feature_dim, max_len, device):
    generator = Generator(
        feat_dim=feature_dim,
        max_len=max_len,
        d_model=cfg["d_model_G"],
        n_heads=cfg["n_heads_G"],
        num_layers=cfg["num_layers_G"],
        dim_feedforward=cfg["dim_feedforward_G"],
        pos_encoding=cfg["pos_encoding_G"],
    )
    discriminator = TwoOutputDiscriminator(
        feat_dim=feature_dim,
        max_len=max_len,
        d_model=cfg["d_model_D"],
        n_heads=cfg["n_heads_D"],
        num_layers=cfg["num_layers_D"],
        dim_feedforward=cfg["dim_feedforward_D"],
        hidden_dim=cfg["hidden_dim"],
        pos_encoding=cfg["pos_encoding_D"],
    )

    if cfg["load_G"] and cfg["G_path"]:
        generator = load_model(generator, cfg["G_path"], change_output=cfg["change_output_G"])
    if cfg["load_D"] and cfg["D_path"]:
        discriminator = load_model(discriminator, cfg["D_path"], change_output=cfg["change_output_D"])

    return generator.to(device), discriminator.to(device)


def corrupt_inputs(batch, mask_ratio, noise_std):
    mask = torch.rand_like(batch) > mask_ratio
    noise = torch.randn_like(batch) * noise_std
    return batch * mask + noise


def pretrain_generator_if_requested(cfg, generator, optimizer, minority_loader, device, logger):
    if not cfg["pretrain_generator"]:
        return
    criterion = nn.MSELoss()
    best_loss = float("inf")
    for epoch in range(cfg["pretrain_epochs"]):
        generator.train()
        running_loss = 0.0
        for clean_batch in minority_loader:
            clean_batch = clean_batch.to(device)
            noisy_batch = corrupt_inputs(clean_batch, cfg["pretrain_mask_ratio"], cfg["pretrain_noise_std"])
            optimizer.zero_grad()
            reconstruction = generator(noisy_batch)
            loss = criterion(reconstruction, clean_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / max(1, len(minority_loader))
        logger.log_pretrain(epoch + 1, avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            logger.save_model(generator, "best_generator_pretrain")


def build_classifier_batch(cfg, train_data, train_labels, minority_batch, majority_tensor, seed):
    if cfg["balance_mode"] == "undersample":
        clf_x, clf_y = balance_binary_classes_by_undersampling(train_data, train_labels, seed=seed)
    elif cfg["balance_mode"] == "oversample":
        clf_x, clf_y = balance_binary_classes_by_oversampling(train_data, train_labels, seed=seed)
    else:
        count = len(minority_batch)
        indices = torch.randint(0, majority_tensor.shape[0], (count,))
        majority_batch = majority_tensor[indices].cpu().numpy()
        clf_x = np.concatenate([minority_batch.cpu().numpy(), majority_batch], axis=0)
        clf_y = np.concatenate([np.ones(count), np.zeros(count)], axis=0)

    dataset = TensorDataset(
        torch.tensor(clf_x, dtype=torch.float32),
        torch.tensor(clf_y, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=min(cfg["eval_batch_size"], cfg["batch_size"]), shuffle=True)


def train_epoch(cfg, generator, discriminator, g_optimizer, d_optimizer, minority_loader, bundle, device):
    bce_loss = nn.BCEWithLogitsLoss()
    total_g_loss = 0.0
    total_d_loss = 0.0

    for step, real_minority in enumerate(tqdm(minority_loader, desc="GAN Training", leave=False)):
        real_minority = real_minority.to(device)
        batch_size, seq_len, feat_dim = real_minority.shape

        for _ in range(cfg["train_steps_D"]):
            d_optimizer.zero_grad()
            real_rf_logits, _ = discriminator(real_minority)
            real_rf_labels = torch.ones_like(real_rf_logits)

            noise = torch.randn(batch_size, seq_len, feat_dim, device=device)
            fake_samples = generator(noise)
            fake_rf_logits, _ = discriminator(fake_samples.detach())
            fake_rf_labels = torch.zeros_like(fake_rf_logits)

            clf_loader = build_classifier_batch(
                cfg,
                bundle["normalized_data"],
                bundle["binary_labels"],
                real_minority.detach(),
                bundle["majority_tensor"],
                cfg["seed"] + step,
            )
            clf_loss = discriminator_clf_loss(discriminator, clf_loader, bce_loss, device)
            d_loss = (1 - cfg["clf_weight_D"]) * (
                bce_loss(real_rf_logits, real_rf_labels) + bce_loss(fake_rf_logits, fake_rf_labels)
            ) + cfg["clf_weight_D"] * clf_loss
            if cfg["l1_lambda_D"] > 0:
                d_loss = d_loss + cfg["l1_lambda_D"] * sum(
                    parameter.abs().sum() for parameter in discriminator.parameters() if parameter.requires_grad
                )
            d_loss.backward()
            d_optimizer.step()

        g_optimizer.zero_grad()
        noise = torch.randn(batch_size, seq_len, feat_dim, device=device)
        fake_samples = generator(noise)
        fake_rf_logits, _ = discriminator(fake_samples)
        adv_loss = bce_loss(fake_rf_logits, torch.ones_like(fake_rf_logits))

        majority_indices = torch.randint(0, bundle["majority_tensor"].shape[0], (batch_size,))
        majority_samples = bundle["majority_tensor"][majority_indices].to(device)
        classifier_inputs = torch.cat([fake_samples, majority_samples], dim=0)
        classifier_targets = torch.cat(
            [torch.ones(batch_size, device=device), torch.zeros(batch_size, device=device)],
            dim=0,
        ).view(-1, 1)
        _, clf_logits = discriminator(classifier_inputs)
        gen_clf_loss = bce_loss(clf_logits, classifier_targets)
        g_loss = (1 - cfg["clf_weight_G"]) * adv_loss + cfg["clf_weight_G"] * gen_clf_loss
        if cfg["l1_lambda_G"] > 0:
            g_loss = g_loss + cfg["l1_lambda_G"] * sum(
                parameter.abs().sum() for parameter in generator.parameters() if parameter.requires_grad
            )
        g_loss.backward()
        g_optimizer.step()

        total_d_loss += d_loss.item()
        total_g_loss += g_loss.item()

    num_batches = max(1, len(minority_loader))
    return total_g_loss / num_batches, total_d_loss / num_batches


def maybe_run_evaluation(cfg, epoch, generator, discriminator, bundle, test_sets, device, logger, tracker):
    if (epoch + 1) % cfg["save_every"] != 0:
        return

    if cfg["evaluate_D"]:
        results = {}
        avg_dtp = 0.0
        for pattern, payload in test_sets.items():
            result = evaluate_discriminator(discriminator, payload["loader"], device)
            results[pattern] = {"TSS": result.tss, "HSS2": result.hss2, "DtP": result.dtp}
            avg_dtp += result.dtp
        avg_dtp /= max(1, len(test_sets))
        logger.logger.info(f"Classification Evaluation | Epoch {epoch + 1} | Avg DtP: {avg_dtp:.4f}")
        for pattern, result in results.items():
            logger.logger.info(
                f"  [{pattern}] TSS: {result['TSS']:.4f} | HSS2: {result['HSS2']:.4f} | DtP: {result['DtP']:.4f}"
            )
        if avg_dtp > tracker["best_dtp_D"]:
            tracker["best_dtp_D"] = avg_dtp
            tracker["best_epoch_D"] = epoch + 1
            tracker["best_results_D"] = results
            logger.save_model(discriminator, "best_discriminator")

    if cfg["evaluate_G"]:
        results, eval_epoch, avg_dtp = evaluate_generator(
            generator=generator,
            train_majority=bundle["normalizer"].denormalize(bundle["majority_data"]),
            train_minority_count=len(bundle["minority_data"]),
            test_sets=test_sets,
            normalizer=bundle["normalizer"],
            cfg=cfg,
            device=device,
        )
        logger.logger.info(
            f"Generation Evaluation | GAN Epoch {epoch + 1} | Evaluator Best Epoch: {eval_epoch} | Avg DtP: {avg_dtp:.4f}"
        )
        for pattern, result in results.items():
            logger.logger.info(
                f"  [{pattern}] TSS: {result['TSS']:.4f} | HSS2: {result['HSS2']:.4f} | DtP: {result['DtP']:.4f}"
            )
        if avg_dtp > tracker["best_dtp_G"]:
            tracker["best_dtp_G"] = avg_dtp
            tracker["best_epoch_G"] = epoch + 1
            tracker["best_results_G"] = results
            logger.save_model(generator, "best_generator")


def persist_results(cfg, dataset_name, logger, tracker):
    rows = []
    if cfg["evaluate_D"] and tracker["best_results_D"]:
        for pattern, result in tracker["best_results_D"].items():
            rows.append([
                logger.timestamp,
                "PreTSGAN Classification",
                dataset_name,
                cfg["epochs"],
                tracker["best_epoch_D"],
                pattern,
                round(result["TSS"], 3),
                round(result["HSS2"], 3),
                round(result["DtP"], 3),
                round(tracker["best_dtp_D"], 3),
            ])
    if cfg["evaluate_G"] and tracker["best_results_G"]:
        for pattern, result in tracker["best_results_G"].items():
            rows.append([
                logger.timestamp,
                "PreTSGAN Generation",
                dataset_name,
                cfg["epochs"],
                tracker["best_epoch_G"],
                pattern,
                round(result["TSS"], 3),
                round(result["HSS2"], 3),
                round(result["DtP"], 3),
                round(tracker["best_dtp_G"], 3),
            ])
    if rows:
        append_results(cfg["result_file"], rows)


def main():
    args = Options().parse()
    cfg = vars(args)
    print("Running command:", " ".join(["python"] + os.sys.argv))

    set_seed(cfg["seed"])
    device = setup_device(cfg["gpu"])
    dataset_name = os.path.basename(cfg["data_dir"].rstrip("/"))

    bundle = load_training_bundle(cfg)
    test_sets = load_test_sets(cfg, bundle["normalizer"])

    generator, discriminator = build_models(
        cfg,
        bundle["reader"].feature_dim,
        bundle["reader"].max_len,
        device,
    )
    g_optimizer = optim.Adam(generator.parameters(), lr=cfg["lr_G"], betas=(0.5, 0.9))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=cfg["lr_D"], betas=(0.5, 0.9))

    logger = GANLogger(cfg, cfg["data_dir"])
    logger.log_model(generator, "Generator")
    logger.log_model(discriminator, "Discriminator")
    logger.logger.info(f"Evaluation mode: {cfg['evaluation_mode']}")
    logger.logger.info(f"Test patterns: {cfg['test_pattern']}")

    pretrain_generator_if_requested(
        cfg,
        generator,
        g_optimizer,
        bundle["minority_loader"],
        device,
        logger,
    )

    tracker = {
        "best_dtp_D": float("-inf"),
        "best_epoch_D": -1,
        "best_results_D": {},
        "best_dtp_G": float("-inf"),
        "best_epoch_G": -1,
        "best_results_G": {},
    }

    start = time.time()
    logger.logger.info("Training:")
    for epoch in range(cfg["epochs"]):
        g_loss, d_loss = train_epoch(
            cfg,
            generator,
            discriminator,
            g_optimizer,
            d_optimizer,
            bundle["minority_loader"],
            bundle,
            device,
        )
        logger.log_epoch(epoch + 1, g_loss, d_loss)
        maybe_run_evaluation(cfg, epoch, generator, discriminator, bundle, test_sets, device, logger, tracker)

    persist_results(cfg, dataset_name, logger, tracker)
    elapsed = int(time.time() - start)
    logger.logger.info(
        f"Best generator epoch: {tracker['best_epoch_G']} | Best discriminator epoch: {tracker['best_epoch_D']}"
    )
    logger.logger.info(f"Total training time: {elapsed // 3600}h {(elapsed % 3600) // 60}m {elapsed % 60}s")


if __name__ == "__main__":
    main()
