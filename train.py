"""SACV-Net 학습·평가 (Gated Cross-Attention vs Late Fusion ablation).

사용법:
    python train.py --train data/train.jsonl --val data/val.jsonl --test data/test.jsonl --model gated
    python train.py ... --model late
손실 = CE(피싱) + CE(음성 변조). 위험 판정 = 피싱 확률 > 0.5 AND 변조 확률 > 0.5
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Wav2Vec2FeatureExtractor

from dataset import CallDataset

TEXT_MODEL = "snunlp/KR-ELECTRA-discriminator"
AUDIO_MODEL = "facebook/hubert-base-ls960"


def build_model(kind):
    if kind == "gated":
        from inference_engine import SACVNet
        return SACVNet(kobert_name=TEXT_MODEL, hubert_name=AUDIO_MODEL)
    from late_fusion import LateFusion
    return LateFusion(TEXT_MODEL, AUDIO_MODEL)


def run_epoch(model, loader, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    ce = nn.CrossEntropyLoss()
    probs_p, probs_s, y_p, y_s, losses = [], [], [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.set_grad_enabled(train):
            out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                        audio_values=b["audio_values"], raw_audio_mask=b["raw_audio_mask"])
            loss = ce(out["logits_phishing"], b["label_phishing"]) + ce(out["logits_synthetic"], b["label_synthetic"])
        if train:
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        losses.append(loss.item())
        probs_p.append(out["logits_phishing"].softmax(-1)[:, 1].detach().cpu())
        probs_s.append(out["logits_synthetic"].softmax(-1)[:, 1].detach().cpu())
        y_p.append(b["label_phishing"].cpu()); y_s.append(b["label_synthetic"].cpu())
    pp, ps = torch.cat(probs_p).numpy(), torch.cat(probs_s).numpy()
    yp, ys = torch.cat(y_p).numpy(), torch.cat(y_s).numpy()
    return float(np.mean(losses)), metrics(pp, ps, yp, ys)


def metrics(pp, ps, yp, ys):
    y_risk = (yp & ys).astype(int)
    pred_risk = ((pp > 0.5) & (ps > 0.5)).astype(int)
    risk_score = pp * ps
    m = {"risk_acc": accuracy_score(y_risk, pred_risk), "risk_f1": f1_score(y_risk, pred_risk, zero_division=0),
         "phishing_acc": accuracy_score(yp, pp > 0.5), "synthetic_acc": accuracy_score(ys, ps > 0.5),
         "risk_confusion": confusion_matrix(y_risk, pred_risk, labels=[0, 1]).tolist()}
    if len(set(y_risk)) == 2:
        m["risk_auc"] = roc_auc_score(y_risk, risk_score)
    # '변조만 있고 피싱은 아닌' 정상 통화(Case C)에서의 오탐 수
    case_c = (yp == 0) & (ys == 1)
    m["case_c_false_alarms"] = int(pred_risk[case_c].sum())
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--val", required=True); ap.add_argument("--test", required=True)
    ap.add_argument("--model", choices=["gated", "late"], default="gated")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(AUDIO_MODEL)
    sets = {k: CallDataset(getattr(a, k), tok, fe) for k in ("train", "val", "test")}
    loaders = {k: DataLoader(d, batch_size=a.batch_size, shuffle=(k == "train"), collate_fn=d.collate)
               for k, d in sets.items()}

    model = build_model(a.model).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    os.makedirs(a.out, exist_ok=True)
    ckpt = os.path.join(a.out, f"best_{a.model}.pt")
    best = -1.0
    for ep in range(1, a.epochs + 1):
        tr_loss, _ = run_epoch(model, loaders["train"], device, opt)
        va_loss, va = run_epoch(model, loaders["val"], device)
        print(f"ep{ep:02d} train {tr_loss:.4f} | val {va_loss:.4f} risk_f1 {va['risk_f1']:.4f}")
        if va["risk_f1"] > best:
            best = va["risk_f1"]; torch.save({"model_state": model.state_dict()}, ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device)["model_state"])
    _, te = run_epoch(model, loaders["test"], device)
    if hasattr(model, "alpha"):
        te["gate_tanh_alpha"] = float(torch.tanh(model.alpha).item())
    print(json.dumps(te, ensure_ascii=False, indent=2))
    json.dump(te, open(os.path.join(a.out, f"test_{a.model}.json"), "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
