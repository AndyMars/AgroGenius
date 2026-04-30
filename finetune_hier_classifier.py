#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
分段形式（5000 × 64）下游表型分类微调脚本（单机单卡）

核心设计：
    - 每个样本包含 num_segments=5000 个片段，每片段长度 seg_len=64（单位：6-mer token）
    - 先用预训练 DNAModel 对每个片段做编码： [B, 5000, 64] → [B, 5000, 64, d_model]
    - 在片段内部做 mean pooling：       → [B, 5000, d_model]
    - 对 5000 个片段再 pooling：         → [B, d_model]
    - 接线性分类头，做交叉熵训练

用法（对一个任务）示例：
    python finetune_hier_classifier.py \
        --ckpt dna_model/model_best.pt \
        --task_file ./downstream/data/zhugao.txt \
        --out_path ./downstream/model/zhugao_classifier.pth \
        --data_dir ./data \
        --device auto
"""

import argparse
import copy
import csv
import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from plant_lm_train import Config, DNAModel  # 你的预训练代码里的定义


# ====================
# 与预训练一致的工具函数
# ====================

def six_mer_to_index(six_mer: str) -> int:
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    idx = 0
    for i, b in enumerate(six_mer):
        idx += base_map[b] * (4 ** (5 - i))
    return idx


def clean_sequence(seq: str) -> str:
    return seq.upper().replace("N", "")


def select_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[WARN] CUDA requested but not available, fallback to CPU.")
        return torch.device("cpu")

    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ====================
# 下游数据集：每样本 5000×64
# ====================

class SoySegmentDataset(Dataset):
    """
    输入文件可以是 txt/csv/tsv，只要：
        - 第一行是表头
        - 列之间用统一分隔符（tab / 空格 / 逗号等）

    列结构大致为：
        Sample_ID, Phenotype, geneType1, geneType2, ..., geneTypeK(≈5000)

    每个 geneTypeX 对应一个“片段”，长度为 seg_len=64（单位：6-mer token）。

    默认假设 geneTypeX 列里存的是 "ACGT..." 碱基字符串，
    会在这里再切分成 6-mer → bucket index；如果你那边已经是 index 序列，
    改 dna_segment_to_tokens() 即可。
    """

    def __init__(
        self,
        file_path: Path,
        config: Config,
        label_col: str = "Phenotype",
        gene_prefix: str = "geneType",
        seg_len: int | None = None,
        max_segments: int | None = 5000,
    ):
        super().__init__()
        self.config = config
        self.label_col = label_col
        self.gene_prefix = gene_prefix
        self.max_segments = max_segments

        with open(file_path, "r", newline="") as handle:
            sample = handle.read(4096)
            handle.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters="\t,; ")
            except Exception:
                class FallbackDialect(csv.excel):
                    delimiter = "\t"

                dialect = FallbackDialect

            reader = csv.DictReader(handle, dialect=dialect)
            self.rows = list(reader)

        if not self.rows:
            raise ValueError(f"No rows loaded from {file_path}")

        fieldnames = list(self.rows[0].keys())

        # all geneType* columns
        gene_cols = [c for c in fieldnames if c and c.startswith(self.gene_prefix)]
        if not gene_cols:
            raise ValueError(
                f"No columns starting with '{self.gene_prefix}' found in {file_path}"
            )

        def _suffix_int(c: str) -> int:
            s = c[len(self.gene_prefix):]
            return int(s) if s.isdigit() else 0

        gene_cols = sorted(gene_cols, key=_suffix_int)

        if self.max_segments is not None:
            gene_cols = gene_cols[: self.max_segments]

        self.gene_cols = gene_cols
        self.seg_len = seg_len or self._infer_seg_len()
        print(
            f"[INFO] Using {len(self.gene_cols)} geneType segments per sample "
            f"(from columns {self.gene_cols[0]} .. {self.gene_cols[-1]}), "
            f"seg_len={self.seg_len}"
        )

        # 标签映射
        raw_labels = [row[self.label_col] for row in self.rows]
        uniq_labels = sorted(set(raw_labels))
        self.label_mapping = {v: i for i, v in enumerate(uniq_labels)}
        self.labels = [self.label_mapping[v] for v in raw_labels]

        print(
            f"[INFO] Loaded {len(self.rows)} samples from {file_path}, "
            f"num_classes={len(self.label_mapping)}, label_map={self.label_mapping}"
        )

    def _infer_seg_len(self) -> int:
        inferred = []
        for row in self.rows[: min(32, len(self.rows))]:
            for col in self.gene_cols[: min(16, len(self.gene_cols))]:
                dna = clean_sequence(str(row[col]))
                token_len = len(dna) // 6
                if token_len > 0:
                    inferred.append(token_len)

        if not inferred:
            return 1

        inferred.sort()
        return max(1, inferred[len(inferred) // 2])

    def dna_segment_to_tokens(self, dna: str) -> tuple[list[int], list[bool]]:
        """
        把一个 geneType 片段转成长度 seg_len 的 6-mer bucket 序列。

        默认 dna 是碱基串；如果你那边存的是“空格分隔的整数列表”，
        这里改成解析 int，然后 pad/截断到 seg_len 即可。
        """
        dna = clean_sequence(str(dna))
        tokens = []
        for i in range(0, len(dna) - 5, 6):
            mer = dna[i:i + 6]
            if len(mer) == 6 and all(b in "ACGT" for b in mer):
                tokens.append(six_mer_to_index(mer))
            if len(tokens) >= self.seg_len:
                break

        if len(tokens) == 0:
            return [0] * self.seg_len, [False] * self.seg_len

        valid_len = min(len(tokens), self.seg_len)
        tokens = tokens[:valid_len]
        mask = [True] * valid_len

        if valid_len < self.seg_len:
            pad_len = self.seg_len - valid_len
            tokens.extend([0] * pad_len)
            mask.extend([False] * pad_len)

        return tokens, mask

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        label = self.labels[idx]

        seg_tokens = []
        seg_masks = []
        for col in self.gene_cols:
            dna_seg = row[col]
            tokens, token_mask = self.dna_segment_to_tokens(dna_seg)
            seg_tokens.append(tokens)
            seg_masks.append(token_mask)

        seg_tokens = torch.tensor(seg_tokens, dtype=torch.long)  # [N_seg, L]
        token_mask = torch.tensor(seg_masks, dtype=torch.bool)
        segment_mask = token_mask.any(dim=1)

        return {
            "tokens": seg_tokens,                  # [N_seg, L]
            "token_mask": token_mask,             # [N_seg, L]
            "segment_mask": segment_mask,         # [N_seg]
            "label": torch.tensor(label).long(),   # []
        }


def soy_collate_fn(batch):
    tokens_list = [b["tokens"] for b in batch]
    token_mask_list = [b["token_mask"] for b in batch]
    segment_mask_list = [b["segment_mask"] for b in batch]
    labels = torch.stack([b["label"] for b in batch], dim=0)

    tokens = torch.stack(tokens_list, dim=0).contiguous()  # [B, N_seg, L]
    token_mask = torch.stack(token_mask_list, dim=0).contiguous()
    segment_mask = torch.stack(segment_mask_list, dim=0).contiguous()
    B, N_seg, L = tokens.shape

    # 注意：expand 之后立刻 clone，打断共享 storage，避免 pin_memory 报错
    pos = (
        torch.arange(L, dtype=torch.long)
        .view(1, 1, L)
        .expand(B, N_seg, L)
        .clone()                # 关键一行
        .contiguous()
    )

    return {
        "tokens": tokens,
        "token_mask": token_mask,
        "segment_mask": segment_mask,
        "positions": pos,
        "label": labels,
    }


# ====================
# 分层分类模型：LM + pooling + 线性头
# ====================

class HierDNAClassifier(nn.Module):
    def __init__(self, lm: DNAModel, num_classes: int, freeze_lm: bool = True):
        super().__init__()
        self.lm = lm
        self.freeze_lm = freeze_lm

        if freeze_lm:
            for p in self.lm.parameters():
                p.requires_grad = False
            # 冻结时直接 eval，关掉 dropout 等
            self.lm.eval()

        d_model = self.lm.config.d_model
        self.segment_attention = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1),
        )
        self.classifier = nn.Linear(d_model, num_classes)

    def encode_segments(self, tokens, token_mask, positions, species_ids):
        """
        tokens:   [B, N_seg, L]
        positions:[B, N_seg, L]
        species_ids: [B]
        """
        B, N_seg, L = tokens.shape
        device = next(self.lm.parameters()).device

        tokens = tokens.to(device)
        token_mask = token_mask.to(device)
        positions = positions.to(device)
        species_ids = species_ids.to(device)

        # 展平成 [B*N_seg, L]
        tokens_flat = tokens.view(B * N_seg, L)
        token_mask_flat = token_mask.view(B * N_seg, L)
        positions_flat = positions.view(B * N_seg, L)
        species_flat = species_ids.unsqueeze(1).expand(B, N_seg).reshape(B * N_seg)

        # 冻结 backbone 时，不保存梯度；否则正常反向
        ctx = torch.no_grad() if self.freeze_lm else torch.enable_grad()
        with ctx:
            x = self.lm.encode(tokens_flat, positions_flat, species_flat)

            token_weights = token_mask_flat.unsqueeze(-1).to(x.dtype)
            pooled = (x * token_weights).sum(dim=1)
            denom = token_weights.sum(dim=1).clamp_min(1.0)
            seg_repr = pooled / denom

        seg_repr = seg_repr.view(B, N_seg, -1)  # [B, N_seg, D]
        return seg_repr

    def forward(self, tokens, token_mask, segment_mask, positions, species_ids):
        seg_repr = self.encode_segments(tokens, token_mask, positions, species_ids)
        seg_scores = self.segment_attention(seg_repr).squeeze(-1)
        seg_scores = seg_scores.masked_fill(~segment_mask, torch.finfo(seg_scores.dtype).min)
        attn = torch.softmax(seg_scores, dim=1)
        attn = attn * segment_mask.to(attn.dtype)
        attn = attn / attn.sum(dim=1, keepdim=True).clamp_min(1e-8)
        sample_repr = torch.einsum("bn,bnd->bd", attn, seg_repr)
        logits = self.classifier(sample_repr)
        return logits


def get_species_id(species_list: list[str], species_name: str) -> int:
    lookup = {name.lower(): idx for idx, name in enumerate(species_list)}
    return lookup.get(species_name.lower(), 0)


def stratified_kfold_indices(labels: list[int], n_splits: int, seed: int) -> list[tuple[list[int], list[int]]]:
    grouped: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        grouped.setdefault(label, []).append(index)

    rng = random.Random(seed)
    folds = [[] for _ in range(n_splits)]

    for indices in grouped.values():
        shuffled = indices[:]
        rng.shuffle(shuffled)
        for offset, sample_idx in enumerate(shuffled):
            folds[offset % n_splits].append(sample_idx)

    all_indices = set(range(len(labels)))
    split_indices = []
    for fold_idx in range(n_splits):
        val_idx = sorted(folds[fold_idx])
        train_idx = sorted(all_indices - set(val_idx))
        split_indices.append((train_idx, val_idx))

    return split_indices


def compute_class_weights(labels: list[int], num_classes: int, device: torch.device) -> torch.Tensor:
    counts = torch.zeros(num_classes, dtype=torch.float32)
    for label in labels:
        counts[label] += 1

    weights = counts.sum() / counts.clamp_min(1.0)
    weights = weights / weights.mean()
    return weights.to(device)


def compute_metrics(preds: list[int], labels: list[int], num_classes: int) -> dict:
    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for pred, label in zip(preds, labels):
        confusion[label][pred] += 1

    total = max(len(labels), 1)
    correct = sum(confusion[idx][idx] for idx in range(num_classes))
    accuracy = correct / total

    recalls = []
    f1_scores = []
    for class_idx in range(num_classes):
        tp = confusion[class_idx][class_idx]
        fn = sum(confusion[class_idx]) - tp
        fp = sum(confusion[row][class_idx] for row in range(num_classes)) - tp
        support = tp + fn
        if support > 0:
            recall = tp / support
            precision = tp / max(tp + fp, 1)
            if precision + recall > 0:
                f1_scores.append(2 * precision * recall / (precision + recall))
            else:
                f1_scores.append(0.0)
            recalls.append(recall)

    balanced_accuracy = sum(recalls) / max(len(recalls), 1)
    macro_f1 = sum(f1_scores) / max(len(f1_scores), 1)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_f1": macro_f1,
        "confusion_matrix": confusion,
    }


# ====================
# 加载预训练 LM
# ====================

def load_pretrained_lm(ckpt_path: Path, data_dir: Path, device: torch.device):
    print(f"[INFO] Loading checkpoint from: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    epoch = ckpt.get("epoch", None)
    best_val_loss = ckpt.get("best_val_loss", None)
    if epoch is not None:
        print(f"[INFO] Checkpoint epoch        : {epoch}")
    if best_val_loss is not None:
        print(f"[INFO] Checkpoint best_val_loss: {best_val_loss:.4f}")

    if "config" in ckpt:
        config = ckpt["config"]
        print("[INFO] Loaded Config from checkpoint.")
    else:
        config = Config()
        print("[WARN] No 'config' in checkpoint, using fresh Config().")

    # 构建 species_list（与预训练一致）
    species = []
    if data_dir.exists() and data_dir.is_dir():
        for d in sorted(data_dir.iterdir()):
            if d.is_dir() and not d.name.startswith("."):
                species.append(d.name)
    if not species:
        species = ["Glycine_max", "Glycine_soja"]
        print(f"[WARN] No species subdirs in {data_dir}, fallback to {species}")
    else:
        print(f"[INFO] Detected species_list from data: {species}")

    lm = DNAModel(config, species_list=species)
    state_dict = ckpt["model_state_dict"]
    missing_keys, unexpected_keys = lm.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        print(
            f"[WARN] Missing keys: {len(missing_keys)}, "
            f"Unexpected keys: {len(unexpected_keys)}"
        )
        if missing_keys:
            print("  Missing (first 10):", missing_keys[:10])
        if unexpected_keys:
            print("  Unexpected (first 10):", unexpected_keys[:10])
    else:
        print("[INFO] LM state_dict loaded cleanly.")

    lm.to(device)
    return lm, config, species


# ====================
# 训练循环
# ====================

def train_classifier(
    classifier: HierDNAClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    species_id: int,
    class_weights: torch.Tensor,
    num_epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
):
    classifier.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, classifier.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    best_val_macro_f1 = -math.inf
    best_state = None

    for epoch in range(num_epochs):
        classifier.train()
        running_loss = 0.0
        total = 0

        for batch in train_loader:
            tokens = batch["tokens"].to(device)
            token_mask = batch["token_mask"].to(device)
            segment_mask = batch["segment_mask"].to(device)
            positions = batch["positions"].to(device)
            labels = batch["label"].to(device)

            species_ids = torch.full(
                (tokens.size(0),),
                species_id,
                dtype=torch.long,
                device=device,
            )

            logits = classifier(tokens, token_mask, segment_mask, positions, species_ids)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * tokens.size(0)
            total += tokens.size(0)

        avg_train_loss = running_loss / max(total, 1)

        # 验证
        classifier.eval()
        val_loss = 0.0
        val_total = 0
        preds_all = []
        labels_all = []

        with torch.no_grad():
            for batch in val_loader:
                tokens = batch["tokens"].to(device)
                token_mask = batch["token_mask"].to(device)
                segment_mask = batch["segment_mask"].to(device)
                positions = batch["positions"].to(device)
                labels = batch["label"].to(device)
                species_ids = torch.full(
                    (tokens.size(0),),
                    species_id,
                    dtype=torch.long,
                    device=device,
                )

                logits = classifier(tokens, token_mask, segment_mask, positions, species_ids)
                loss = criterion(logits, labels)

                val_loss += loss.item() * tokens.size(0)
                val_total += tokens.size(0)

                preds = logits.argmax(dim=-1)
                preds_all.extend(preds.cpu().tolist())
                labels_all.extend(labels.cpu().tolist())

        avg_val_loss = val_loss / max(val_total, 1)
        metrics = compute_metrics(preds_all, labels_all, classifier.classifier.out_features)

        print(
            f"[Epoch {epoch}] "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"val_acc={metrics['accuracy']:.4f} | "
            f"val_bal_acc={metrics['balanced_accuracy']:.4f} | "
            f"val_macro_f1={metrics['macro_f1']:.4f}"
        )

        if metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = metrics["macro_f1"]
            best_state = {
                "model_state_dict": copy.deepcopy(classifier.state_dict()),
                "best_val_loss": avg_val_loss,
                "best_metrics": metrics,
            }

    return best_state


# ====================
# main
# ====================

def parse_args():
    p = argparse.ArgumentParser(description="Hierarchical finetuning for phenotype classification")
    p.add_argument("--ckpt", type=str, required=True,
                   help="Path to pretrained LM checkpoint, e.g. dna_model/model_best.pt")
    p.add_argument("--task_file", type=str, required=True,
                   help="Downstream txt/csv/tsv path (每行包含 ~5000 个 geneType 列)")
    p.add_argument("--data_dir", type=str, default="./data",
                   help="Species data dir used in pretraining (for species_list)")
    p.add_argument("--out_path", type=str, required=True,
                   help="Where to save finetuned classifier .pth")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--batch_size", type=int, default=4,
                   help="Batch size in units of samples（每个样本已经包含5000个片段）")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n_splits", type=int, default=5,
                   help="Number of stratified CV folds")
    p.add_argument("--seg_len", type=int, default=0,
                   help="Tokens per segment; 0 means infer from data")
    p.add_argument("--species_name", type=str, default="Glycine_max",
                   help="Species name used to resolve species embedding")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--freeze_lm", action="store_true",
                   help="Freeze LM parameters (建议先开着)")
    p.add_argument("--no_freeze_lm", dest="freeze_lm", action="store_false")
    p.set_defaults(freeze_lm=True)
    return p.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)

    ckpt_path = Path(args.ckpt)
    task_file = Path(args.task_file)
    data_dir = Path(args.data_dir)
    out_path = Path(args.out_path)
    device = select_device(args.device)

    print(f"[INFO] Using device : {device}")
    print(f"[INFO] Task file    : {task_file}")
    print(f"[INFO] Output path  : {out_path}")

    lm, config, species_list = load_pretrained_lm(ckpt_path, data_dir, device)
    species_id = get_species_id(species_list, args.species_name)

    full_ds = SoySegmentDataset(
        task_file,
        config=config,
        seg_len=args.seg_len if args.seg_len > 0 else None,
    )
    num_classes = len(full_ds.label_mapping)
    min_class_count = min(full_ds.labels.count(label) for label in set(full_ds.labels))
    n_splits = min(args.n_splits, min_class_count)

    if n_splits < 2:
        raise ValueError("Need at least 2 samples in every class for cross-validation.")

    print(f"[INFO] freeze_lm = {args.freeze_lm}")
    print(f"[INFO] num_classes = {num_classes}, label_map = {full_ds.label_mapping}")

    folds = stratified_kfold_indices(full_ds.labels, n_splits=n_splits, seed=args.seed)
    cv_metrics = []
    best_state = None
    best_fold_metric = -math.inf

    for fold_id, (train_idx, val_idx) in enumerate(folds, start=1):
        print(f"[INFO] Fold {fold_id}/{n_splits}: train={len(train_idx)} val={len(val_idx)}")

        train_ds = torch.utils.data.Subset(full_ds, train_idx)
        val_ds = torch.utils.data.Subset(full_ds, val_idx)

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            collate_fn=soy_collate_fn,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            collate_fn=soy_collate_fn,
        )

        lm, config, species_list = load_pretrained_lm(ckpt_path, data_dir, device)
        classifier = HierDNAClassifier(lm, num_classes=num_classes, freeze_lm=args.freeze_lm)
        class_weights = compute_class_weights([full_ds.labels[idx] for idx in train_idx], num_classes, device)

        fold_state = train_classifier(
            classifier,
            train_loader,
            val_loader,
            device,
            species_id=species_id,
            class_weights=class_weights,
            num_epochs=args.epochs,
            lr=args.lr,
        )

        if fold_state is None:
            continue

        fold_metrics = fold_state["best_metrics"]
        fold_metrics = {"fold": fold_id, **fold_metrics}
        cv_metrics.append(fold_metrics)
        print(
            f"[INFO] Fold {fold_id} best: "
            f"acc={fold_metrics['accuracy']:.4f} | "
            f"bal_acc={fold_metrics['balanced_accuracy']:.4f} | "
            f"macro_f1={fold_metrics['macro_f1']:.4f}"
        )

        if fold_metrics["macro_f1"] > best_fold_metric:
            best_fold_metric = fold_metrics["macro_f1"]
            best_state = fold_state
            best_state["best_fold"] = fold_id

    if best_state is None:
        print("[WARN] No best_state captured, nothing saved.")
        return

    summary = {
        "n_splits": n_splits,
        "metrics": cv_metrics,
        "mean_accuracy": sum(m["accuracy"] for m in cv_metrics) / max(len(cv_metrics), 1),
        "mean_balanced_accuracy": sum(m["balanced_accuracy"] for m in cv_metrics) / max(len(cv_metrics), 1),
        "mean_macro_f1": sum(m["macro_f1"] for m in cv_metrics) / max(len(cv_metrics), 1),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_state["config"] = config
    best_state["species_list"] = species_list
    best_state["label_mapping"] = full_ds.label_mapping
    best_state["freeze_lm"] = args.freeze_lm
    best_state["species_name"] = args.species_name
    best_state["species_id"] = species_id
    best_state["seg_len"] = full_ds.seg_len
    best_state["cv_summary"] = summary

    torch.save(best_state, out_path)
    print(f"[DONE] Saved classifier to {out_path}")

    summary_path = out_path.with_suffix(".cv_metrics.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[DONE] Saved CV summary to {summary_path}")


if __name__ == "__main__":
    main()