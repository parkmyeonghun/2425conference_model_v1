"""SACV-Net 학습 데이터셋.

jsonl 한 줄 = 통화 1건
  {"audio_path": "...wav", "text": "통화 전사문", "label_phishing": 0|1, "label_synthetic": 0|1}

데이터 4가지 경우
  A 정상 음성            phishing=0, synthetic=0
  B 피싱 대본 TTS        phishing=1, synthetic=0
  C 정상 음성 변조(RVC)  phishing=0, synthetic=1
  D 피싱 음성 변조(RVC)  phishing=1, synthetic=1   ← 위험(risk) = 피싱 AND 변조
"""
import json
from typing import Dict, List

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset

SAMPLE_RATE = 16000


def risk_label(phishing: int, synthetic: int) -> int:
    """피싱과 음성 변조가 동시에 성립할 때만 위험(1)."""
    return int(bool(phishing) and bool(synthetic))


def read_jsonl(path: str) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class CallDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, feature_extractor, max_text_len=256, audio_sec=5.0):
        self.rows = read_jsonl(jsonl_path)
        self.tok, self.fe = tokenizer, feature_extractor
        self.max_text_len, self.n_samples = max_text_len, int(audio_sec * SAMPLE_RATE)

    def __len__(self):
        return len(self.rows)

    def _load_audio(self, path):
        wav, sr = torchaudio.load(path)
        wav = wav.mean(0)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        wav = wav[: self.n_samples]                       # 길이 차이가 라벨 단서가 되지 않도록 고정 길이로 자름
        wav = wav / (wav.abs().max() + 1e-8)               # 음량 정규화
        return wav.numpy().astype(np.float32)

    def __getitem__(self, i):
        r = self.rows[i]
        return {"text": r["text"], "audio": self._load_audio(r["audio_path"]),
                "label_phishing": int(r["label_phishing"]), "label_synthetic": int(r["label_synthetic"])}

    def collate(self, batch):
        tok = self.tok([b["text"] for b in batch], max_length=self.max_text_len, padding="max_length",
                       truncation=True, return_tensors="pt")
        fe = self.fe([b["audio"] for b in batch], sampling_rate=SAMPLE_RATE, padding=True,
                     return_attention_mask=True, return_tensors="pt")
        lp = torch.tensor([b["label_phishing"] for b in batch])
        ls = torch.tensor([b["label_synthetic"] for b in batch])
        return {"input_ids": tok["input_ids"], "attention_mask": tok["attention_mask"],
                "audio_values": fe["input_values"], "raw_audio_mask": fe["attention_mask"],
                "label_phishing": lp, "label_synthetic": ls, "label_risk": lp & ls}
