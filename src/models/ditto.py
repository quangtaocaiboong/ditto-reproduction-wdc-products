"""Re-implementation of Ditto (Li et al., PVLDB 2020) as run in WDC Products (Peeters et al., EDBT 2024).

Verified settings (quotes in research/literature_review.md, verification round 4):
  - RoBERTa-base; data augmentation with the *delete* operator (MixDA); batch 64; lr 5e-5,
    linearly decreasing schedule with warmup; 50 epochs; best checkpoint by validation F1;
    3 runs, mean F1 reported (WDC Products Sec. 5.1).
  - Serialization  COL attr VAL value ... ; pair = [CLS] left [SEP] right [SEP]; fp16;
    MixDA lambda ~ Beta(0.8, 0.8) (Ditto paper Sec. 2.3, 3.3, 4.2).
Assumptions (not stated in the sources; logged in experiment_protocol.md):
  A1 max_len 256 (Ditto default)   A2 attributes serialized: title, brand, description, price, priceCurrency
  A3 warmup ratio 0.05             A4 COL/VAL as plain words (no new special tokens)
  A5 MixDA mixes the final-layer [CLS] encodings; no constraint on lambda
  A6 span-delete removes 1-4 consecutive tokens, never COL/VAL markers or the pair separator
"""
from __future__ import annotations

import gc
import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from ..data.attributes import ATTRS, attrs_from_row
from ..data.wdc import clean_text
from ..evaluation.metrics import binary_metrics, tune_threshold

ATTR_ORDER = ("title", "brand", "description", "price", "priceCurrency")
PAIR_SEP = " ||| "            # internal marker used only while augmenting a pair
MARKERS = {"COL", "VAL"}


# ----------------------------------------------------------------------------- config
@dataclass
class DittoConfig:
    name: str = "ditto"
    lm: str = "roberta-base"
    max_len: int = 256                 # A1
    batch_size: int = 64               # WDC Products
    micro_batch: int = 16              # gradient accumulation: batch_size / micro_batch steps
    lr: float = 5e-5                   # WDC Products
    warmup_ratio: float = 0.05         # A3
    weight_decay: float = 0.0
    epochs: int = 50                   # WDC Products
    patience: int | None = None        # None = no early stopping (Ditto); 10 for plain RoBERTa (WDC)
    da: str | None = "del"             # WDC Products: delete operator; None = no augmentation
    alpha_aug: float = 0.8             # Ditto paper
    fp16: bool = True
    seed: int = 42
    attrs: tuple = ATTR_ORDER          # A2
    attr_dk: str | None = None         # None | "col" | "col_none"   (our extension, methodology Part B)
    ckpt_every: int = 5                # full training state saved every k epochs (for Colab resume)


# ----------------------------------------------------------------------------- text
def serialize_ditto(row, attrs=ATTR_ORDER) -> str:
    parts = []
    for a in attrs:
        v = clean_text(row[a]) if a in row else ""
        parts.append(f"COL {a} VAL {v}")
    return " ".join(parts)


def attribute_column(row, none_values: bool = False) -> str:
    """AttrDK-col: one extra column with normalized extracted attributes."""
    a = attrs_from_row(row)
    vals = []
    for k in ATTRS:
        v = "none" if none_values or not a[k] else " ".join(sorted(a[k]))
        vals.append(f"{k} {v}")
    return "COL attributes VAL " + " ".join(vals)


def build_texts(offers, cfg: DittoConfig) -> dict:
    """offer id -> Ditto input string for this configuration."""
    first = offers.drop_duplicates("id").set_index("id", drop=False)
    out = {}
    for oid, row in first.iterrows():
        s = serialize_ditto(row, cfg.attrs)
        if cfg.attr_dk in ("col", "col_none"):
            s = s + " " + attribute_column(row, none_values=(cfg.attr_dk == "col_none"))
        out[oid] = s
    return out


def span_delete(text: str, rng: random.Random, max_span: int = 4) -> str:
    """A6: delete a random span of 1..max_span tokens that contains no marker / separator."""
    toks = text.split(" ")
    protected = {i for i, t in enumerate(toks) if t in MARKERS or t == "|||"}
    for _ in range(10):
        L = rng.randint(1, max_span)
        if len(toks) <= L:
            return text
        s = rng.randrange(0, len(toks) - L + 1)
        if not any(i in protected for i in range(s, s + L)):
            return " ".join(toks[:s] + toks[s + L:])
    return text


# ----------------------------------------------------------------------------- data
class PairDataset(Dataset):
    def __init__(self, pairs, texts: dict, tokenizer, max_len: int, da: str | None = None, seed: int = 0):
        self.left = [texts[i] for i in pairs["id_left"]]
        self.right = [texts[i] for i in pairs["id_right"]]
        self.y = pairs["label"].astype(int).tolist()
        self.tok, self.max_len, self.da = tokenizer, max_len, da
        self.rng = random.Random(seed)
        self.enc = [self._encode(l, r) for l, r in zip(self.left, self.right)]

    def _encode(self, l, r):
        return self.tok(l, r, truncation="longest_first", max_length=self.max_len)["input_ids"]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {"ids": self.enc[i], "y": self.y[i]}
        if self.da == "del":
            aug = span_delete(self.left[i] + PAIR_SEP + self.right[i], self.rng)
            l, _, r = aug.partition(PAIR_SEP)
            item["aug"] = self._encode(l, r if r else self.right[i])
        return item


def make_collate(pad_id: int):
    def pad(seqs, L):
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s); mask[j, :len(s)] = 1
        return ids, mask

    def collate(batch):
        has_aug = "aug" in batch[0]
        L = max(len(b["ids"]) for b in batch)
        if has_aug:
            L = max(L, max(len(b["aug"]) for b in batch))
        out = {"y": torch.tensor([b["y"] for b in batch])}
        out["ids"], out["mask"] = pad([b["ids"] for b in batch], L)
        if has_aug:
            out["aug_ids"], out["aug_mask"] = pad([b["aug"] for b in batch], L)
        return out
    return collate


# ----------------------------------------------------------------------------- model
class DittoModel(nn.Module):
    def __init__(self, lm: str, alpha_aug: float = 0.8):
        super().__init__()
        from transformers import AutoModel
        self.lm = AutoModel.from_pretrained(lm)
        self.fc = nn.Linear(self.lm.config.hidden_size, 2)
        self.alpha_aug = alpha_aug

    def _cls(self, ids, mask):
        return self.lm(input_ids=ids, attention_mask=mask)[0][:, 0, :]

    def forward(self, ids, mask, aug_ids=None, aug_mask=None):
        if aug_ids is None:
            return self.fc(self._cls(ids, mask))
        b = ids.size(0)
        enc = self._cls(torch.cat([ids, aug_ids]), torch.cat([mask, aug_mask]))
        lam = float(np.random.beta(self.alpha_aug, self.alpha_aug))      # A5
        return self.fc(enc[:b] * lam + enc[b:] * (1.0 - lam))


# ----------------------------------------------------------------------------- train / eval
def atomic_save(obj, path: Path) -> None:
    """Write to a temporary file, then rename: an interrupted save never leaves a half-written file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def safe_load(path: Path, log=print):
    """Load a checkpoint on CPU. Returns None (and removes the file) if it is corrupt."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:   # truncated / corrupt file, e.g. a Colab disconnect during an old non-atomic save
        log(f"WARNING: {Path(path).name} is unreadable ({type(e).__name__}); it is removed and the seed restarts.")
        Path(path).unlink(missing_ok=True)
        return None


def set_all_seeds(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, fp16) -> np.ndarray:
    model.eval()
    out = []
    for b in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16 and device.type == "cuda"):
            logits = model(b["ids"].to(device), b["mask"].to(device))
        out.append(torch.softmax(logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def ram_status() -> str:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return f"RAM {psutil.Process().memory_info().rss / 2**30:.1f}G proc / {vm.percent:.0f}% used"
    except Exception:
        return ""


def train_ditto(cfg: DittoConfig, train_pairs, valid_pairs, texts: dict, out_dir: Path, log=print,
                work_dir: Path | None = None) -> dict:
    """Train with resume support. Returns {'best_path', 'best_epoch', 'best_val_f1', 'history', ...}.
    work_dir: fast local folder for the large checkpoint files (e.g. /content/...). Writing GB-sized files
    straight to the Google Drive mount repeatedly can exhaust Colab RAM. The best model is copied to out_dir
    at the end. (State in a local work_dir does not survive a new runtime: an interrupted seed then restarts.)"""
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = cfg.fp16 and device.type == "cuda"
    set_all_seeds(cfg.seed)

    tok = AutoTokenizer.from_pretrained(cfg.lm)
    tr = PairDataset(train_pairs, texts, tok, cfg.max_len, cfg.da, seed=cfg.seed)
    va = PairDataset(valid_pairs, texts, tok, cfg.max_len, None)
    collate = make_collate(tok.pad_token_id)
    g = torch.Generator(); g.manual_seed(cfg.seed)
    tr_loader = DataLoader(tr, batch_size=cfg.micro_batch, shuffle=True, collate_fn=collate, generator=g)
    va_loader = DataLoader(va, batch_size=64, shuffle=False, collate_fn=collate)

    model = DittoModel(cfg.lm, cfg.alpha_aug).to(device)
    accum = max(1, cfg.batch_size // cfg.micro_batch)
    steps = math.ceil(len(tr_loader) / accum) * cfg.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sch = get_linear_schedule_with_warmup(opt, int(cfg.warmup_ratio * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    lossf = nn.CrossEntropyLoss()

    ck_dir = Path(work_dir) if work_dir else out_dir
    ck_dir.mkdir(parents=True, exist_ok=True)
    state_path, best_path = ck_dir / "state_last.pt", ck_dir / "model_best.pt"
    st = {"epoch": 0, "best_f1": -1.0, "best_epoch": 0, "bad": 0, "history": []}
    ck = safe_load(state_path, log) if state_path.exists() else None
    if ck is None and best_path.exists():
        best_path.unlink()                          # no valid state: start the seed from scratch
    if ck is not None:
        # every tensor was loaded on CPU: model and optimizer states move to the device when loaded;
        # RNG states must stay CPU ByteTensors (torch.set_rng_state / Generator.set_state require that)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sch.load_state_dict(ck["sch"])
        scaler.load_state_dict(ck["scaler"]); st = ck["st"]
        random.setstate(ck["py_rng"]); np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu().to(torch.uint8))
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu().to(torch.uint8))
        tr.rng.setstate(ck["aug_rng"]); g.set_state(ck["loader_rng"].cpu().to(torch.uint8))
        log(f"[{cfg.name} seed{cfg.seed}] resumed after epoch {st['epoch']}")

    for epoch in range(st["epoch"] + 1, cfg.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        opt.zero_grad(set_to_none=True)
        for k, b in enumerate(tr_loader):
            aug_ids = b["aug_ids"].to(device) if "aug_ids" in b else None
            aug_mask = b["aug_mask"].to(device) if "aug_mask" in b else None
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                logits = model(b["ids"].to(device), b["mask"].to(device), aug_ids, aug_mask)
                loss = lossf(logits.float(), b["y"].to(device)) / accum
            scaler.scale(loss).backward(); tot += loss.item() * accum
            if (k + 1) % accum == 0 or (k + 1) == len(tr_loader):
                scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad(set_to_none=True)
        pv = predict(model, va_loader, device, fp16)
        thr = tune_threshold(va.y, pv); vm = binary_metrics(va.y, pv, thr)
        st["history"].append({"epoch": epoch, "loss": tot / len(tr_loader), "val_f1": vm["f1"], "val_thr": thr,
                              "secs": time.time() - t0})
        improved = vm["f1"] > st["best_f1"]
        if improved:
            st.update(best_f1=vm["f1"], best_epoch=epoch, bad=0)
            atomic_save(model.state_dict(), best_path)
        else:
            st["bad"] += 1
        st["epoch"] = epoch
        log(f"[{cfg.name} seed{cfg.seed}] epoch {epoch:02d} loss={tot / len(tr_loader):.4f} "
            f"val_f1={vm['f1']:.4f}{' *' if improved else ''} ({time.time() - t0:.0f}s) {ram_status()}")
        stop = cfg.patience is not None and st["bad"] >= cfg.patience
        if epoch % cfg.ckpt_every == 0 or epoch == cfg.epochs or stop:
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                         "scaler": scaler.state_dict(), "st": st, "py_rng": random.getstate(),
                         "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                         "aug_rng": tr.rng.getstate(), "loader_rng": g.get_state()}, state_path)
        if stop:
            log(f"[{cfg.name} seed{cfg.seed}] early stop at epoch {epoch}")
            break
    (out_dir / "history.json").write_text(json.dumps(st["history"], indent=2))
    if work_dir:
        final_best = out_dir / "model_best.pt"
        shutil.copyfile(best_path, final_best)          # one streamed copy to Drive per seed
        state_path.unlink(missing_ok=True)
        best_path = final_best
    del model, opt, sch, scaler, tr, va, tr_loader, va_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"best_path": str(best_path), "best_epoch": st["best_epoch"], "best_val_f1": st["best_f1"],
            "epochs_run": st["epoch"], "history": st["history"],
            "train_secs": sum(h["secs"] for h in st["history"])}


def evaluate_ditto(cfg: DittoConfig, best_path, valid_pairs, tests: dict, texts: dict) -> dict:
    """Reload the best checkpoint, tune the threshold on validation, score each test set."""
    from transformers import AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp16 = cfg.fp16 and device.type == "cuda"
    tok = AutoTokenizer.from_pretrained(cfg.lm)
    collate = make_collate(tok.pad_token_id)
    model = DittoModel(cfg.lm, cfg.alpha_aug).to(device)
    model.load_state_dict(torch.load(best_path, map_location="cpu"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def scores(df):
        ds = PairDataset(df, texts, tok, cfg.max_len, None)
        return predict(model, DataLoader(ds, batch_size=64, collate_fn=collate), device, fp16), ds.y

    pv, yv = scores(valid_pairs)
    thr = tune_threshold(yv, pv)
    res = {"threshold": thr, "valid": binary_metrics(yv, pv, thr), "tests": {}}
    for name, df in tests.items():
        t0 = time.time()
        s, y = scores(df)
        res["tests"][name] = {"scores": s, "labels": np.asarray(y), "metrics": binary_metrics(y, s, thr),
                              "metrics_at_0.5": binary_metrics(y, s, 0.5),
                              "latency_ms_per_pair": (time.time() - t0) / len(df) * 1000}
    res["n_params"] = sum(p.numel() for p in model.parameters())
    res["peak_gpu_mb"] = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res
