"""Ablation 기준선: Late Fusion (모달리티별 점수 가중합).

텍스트 분류기와 음성 분류기가 각자 위험 점수를 내고, score = w·text + (1-w)·audio 로 합친다.
한쪽 점수만 높아도 임곗값을 넘을 수 있어 '변조만 있고 피싱은 아닌' 통화에서 오탐이 생기기 쉬운 구조다.
"""
import torch
import torch.nn as nn
from transformers import AutoModel, HubertModel


class LateFusion(nn.Module):
    def __init__(self, text_name, audio_name, text_weight=0.5):
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_name)
        self.audio_encoder = HubertModel.from_pretrained(audio_name)
        for p in list(self.text_encoder.parameters()) + list(self.audio_encoder.parameters()):
            p.requires_grad = False
        self.text_head = nn.Linear(self.text_encoder.config.hidden_size, 2)
        self.audio_head = nn.Linear(self.audio_encoder.config.hidden_size, 2)
        self.text_weight = text_weight

    def forward(self, input_ids, attention_mask, audio_values, raw_audio_mask=None, **_):
        t = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        a = self.audio_encoder(input_values=audio_values, attention_mask=raw_audio_mask).last_hidden_state.mean(1)
        logits_text, logits_audio = self.text_head(t), self.audio_head(a)
        risk = self.text_weight * logits_text.softmax(-1)[:, 1] + (1 - self.text_weight) * logits_audio.softmax(-1)[:, 1]
        return {"logits_phishing": logits_text, "logits_synthetic": logits_audio, "risk_score": risk}
