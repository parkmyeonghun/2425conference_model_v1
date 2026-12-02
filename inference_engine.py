import logging
import torch
import torch.nn as nn
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from transformers import AutoTokenizer, HubertModel, Wav2Vec2FeatureExtractor, AutoModel
import whisper
import time
from contextlib import nullcontext

# ─────────────────────────────────────────────
# 1. 모델 정의 (Gated Cross-Attention)
# ─────────────────────────────────────────────
class SACVNet(nn.Module):
    def __init__(
        self,
        kobert_name: str,
        hubert_name: str,
        hidden_dim: int = 768,
        num_heads: int = 8,
        dropout: float = 0.3,
    ):
        super(SACVNet, self).__init__()

        # Backbone Encoders
        self.text_encoder = AutoModel.from_pretrained(kobert_name)
        self.audio_encoder = HubertModel.from_pretrained(hubert_name)

        # Freeze backbone (과적합 방지)
        for p in self.text_encoder.parameters():
            p.requires_grad = False
        for p in self.audio_encoder.parameters():
            p.requires_grad = False

        # Dimension Projection
        audio_hidden = self.audio_encoder.config.hidden_size
        text_hidden = self.text_encoder.config.hidden_size

        self.audio_proj = nn.Linear(audio_hidden, hidden_dim)
        self.text_proj = nn.Linear(text_hidden, hidden_dim)

        # Cross Attention (Text = Query, Audio = Key/Value)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Gate Parameter (초기엔 텍스트에 의존)
        self.alpha = nn.Parameter(torch.zeros(1))

        # Attention Pooling
        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

        # Classifiers
        self.classifier_phishing = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2)
        )
        self.classifier_synthetic = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2)
        )

    def _build_hidden_mask(self, raw_mask: torch.Tensor, hidden_len: int) -> torch.Tensor:
        raw_mask_float = raw_mask.float().unsqueeze(1)
        hidden_mask = torch.nn.functional.interpolate(
            raw_mask_float, size=hidden_len, mode="nearest"
        ).squeeze(1)
        return (hidden_mask > 0.5).long()

    def forward(
        self,
        input_ids,
        attention_mask,
        audio_values=None,
        raw_audio_mask=None,       # HuBERT에 들어갈 생 오디오 길이 기준 마스크
        audio_features=None,
        audio_hidden_mask=None     # CrossAttention에 들어갈 Hidden 길이 마스크
    ):
        # 1. Audio Encoder
        if audio_features is None:
            # HuBERT에는 반드시 raw_audio_mask를 넣습니다.
            audio_out = self.audio_encoder(input_values=audio_values, attention_mask=raw_audio_mask)
            audio_features = audio_out.last_hidden_state

            # HuBERT를 거친 후, CrossAttention을 위해 마스크 길이를 축소시킵니다.
            if raw_audio_mask is not None:
                audio_hidden_mask = self._build_hidden_mask(raw_audio_mask, audio_features.shape[1])

        # 2. Text Encoder & 3. Projection
        text_out = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = self.text_proj(text_out.last_hidden_state)
        audio_features = self.audio_proj(audio_features)

        # 4. Cross Attention
        audio_padding_mask = None
        if audio_hidden_mask is not None:
            audio_padding_mask = (audio_hidden_mask == 0) # Hidden 길이 기준 마스크 적용!

        cross_out, attn_cross = self.cross_attn(
            query=text_features,
            key=audio_features,
            value=audio_features,
            key_padding_mask=audio_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )

        # 5. Gated Residual Fusion
        gate = torch.tanh(self.alpha)
        fused = text_features + gate * cross_out

        # 6. Attention Pooling
        pool_logits = self.attn_pool(fused).squeeze(-1)
        pool_logits = pool_logits.masked_fill(attention_mask == 0, -1e9)
        attn_text = torch.softmax(pool_logits, dim=-1)

        pooled = torch.sum(fused * attn_text.unsqueeze(-1), dim=1)

        # 7. Classification
        logits_phishing = self.classifier_phishing(pooled)
        logits_synthetic = self.classifier_synthetic(pooled)

        return {
            "logits_phishing": logits_phishing,
            "logits_synthetic": logits_synthetic,
            "attn_text": attn_text,
            "attn_cross": attn_cross,
        }

# ─────────────────────────────────────────────
# 2. 로그 및 데이터 클래스
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
logger = logging.getLogger("SACV-Net")

@dataclass
class DetectionResult:
    is_phishing: bool
    is_synthetic: bool
    prob_phishing: float
    prob_synthetic: float
    top_risky_tokens: List[Tuple[str, float]]
    top_risky_segments: List[Tuple[float, float, float]]
    transcript: str
    audio_duration_sec: float

    def explain(self) -> str:
        lines = ["[판정] " + ("보이스피싱 의심" if self.is_phishing else "정상 통화")]
        lines.append(f"  피싱 확률  : {self.prob_phishing * 100:.1f}%")
        lines.append(f"  AI합성 확률: {self.prob_synthetic * 100:.1f}%")
        if self.top_risky_tokens:
            lines.append(f"[위험 키워드] " + ", ".join([f"'{t}'({w:.2f})" for t, w in self.top_risky_tokens[:5]]))
        if self.top_risky_segments and self.is_synthetic:
            for s, e, score in self.top_risky_segments[:3]:
                lines.append(f"[딥페이크 구간] {s:.1f}s ~ {e:.1f}s  (변조 점수: {score:.2f})")
        if self.is_phishing and self.is_synthetic:
            lines.append("\n[경고] 피싱범이 말한 위험 단어 발화 시점에 AI 음성합성 흔적이 강하게 탐지되었습니다. 즉시 통화를 종료하세요.")
        return "\n".join(lines)

# ─────────────────────────────────────────────
# 3. 추론 엔진
# ─────────────────────────────────────────────
class SACVNetInference:
    _standalone_hubert: bool = False

    def __init__(self, model_path: str, kobert_name: str = "snunlp/KR-ELECTRA-discriminator",
                 hubert_name: str = "facebook/hubert-base-ls960", whisper_model: str = "medium",
                 device: Optional[str] = None, target_sr: int = 16000, use_fp16: bool = True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.target_sr = target_sr
        self.use_fp16 = use_fp16 and self.device.type == "cuda"

        self.model = SACVNet(kobert_name=kobert_name, hubert_name=hubert_name)
        ckpt = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(ckpt.get("model_state", ckpt))
        self.model.eval().to(self.device)

        self.feat_extractor = Wav2Vec2FeatureExtractor.from_pretrained(hubert_name)
        self.tokenizer = AutoTokenizer.from_pretrained(kobert_name)
        self.stt = whisper.load_model(whisper_model)
        logger.info(f"Engine ready | device={self.device} | fp16={self.use_fp16}")

    def _load_audio(self, audio_path: str) -> Tuple[torch.Tensor, float]:
        wav, sr = torchaudio.load(audio_path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.target_sr:
            wav = torchaudio.transforms.Resample(sr, self.target_sr)(wav)
        duration = wav.shape[-1] / self.target_sr
        return wav.squeeze(0), duration

    @staticmethod
    def _validate_model_output(out: dict) -> None:
        required_keys = ["logits_phishing", "logits_synthetic", "attn_text", "attn_cross"]
        missing = [k for k in required_keys if k not in out]
        if missing:
            raise KeyError(f"model output에 필수 key가 없습니다: {missing}")

    @staticmethod
    def _build_hubert_hidden_mask(raw_mask: torch.Tensor, hidden_len: int) -> torch.Tensor:
        raw_mask_float = raw_mask.float().unsqueeze(1)
        hidden_mask = torch.nn.functional.interpolate(raw_mask_float, size=hidden_len, mode="nearest").squeeze(1)
        return (hidden_mask > 0.5).long()

    # =========================================================================
    # 전처리된 배치(DataLoader 출력)를 바로 입력
    # =========================================================================
    @torch.no_grad()
    def predict_from_preprocessed(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        audio_values: torch.Tensor,
        audio_attn_mask: torch.Tensor,
        transcript: str,
        duration_sec: float
    ) -> DetectionResult:
        """전처리된 데이터(Tensor)를 바로 모델에 넣고 결과를 뽑아냅니다."""
        t_start = time.time()

        # 디바이스 이동
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        audio_values = audio_values.to(self.device)
        audio_attn_mask = audio_attn_mask.to(self.device)

        autocast_ctx = torch.cuda.amp.autocast() if self.use_fp16 else nullcontext()
        with autocast_ctx:
            out = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                audio_values=audio_values,
                raw_audio_mask=audio_attn_mask,
            )

        self._validate_model_output(out)

        # XAI 및 결과 포장 로직 호출
        return self._postprocess_and_explain(out, input_ids, attention_mask, duration_sec, transcript, t_start)


    # =========================================================================
    # 원본 오디오 파일 입력 파이프라인
    # =========================================================================
    @torch.no_grad()
    def predict(self, audio_path: str) -> DetectionResult:
        try:
            t_start = time.time()
            wav, duration = self._load_audio(audio_path)
            logger.info(f"Audio loaded | path={audio_path} | duration={duration:.2f}s")

            fe_input = self.feat_extractor(wav.numpy(), sampling_rate=self.target_sr, return_tensors="pt", padding=True)
            audio_values = fe_input["input_values"].to(self.device)
            raw_audio_mask = fe_input["attention_mask"].to(self.device)

            wav_np = wav.numpy().astype(np.float32)
            wav_np = wav_np / (np.max(np.abs(wav_np)) + 1e-8)
            stt_result = self.stt.transcribe(wav_np, language="ko")
            transcript = stt_result["text"].strip()
            logger.info(f"STT complete | transcript_len={len(transcript)}")

            tokens = self.tokenizer(transcript, max_length=256, padding="max_length", truncation=True, return_tensors="pt")
            input_ids = tokens["input_ids"].to(self.device)
            attention_mask = tokens["attention_mask"].to(self.device)

            autocast_ctx = torch.cuda.amp.autocast() if self.use_fp16 else nullcontext()
            with autocast_ctx:
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    audio_values=audio_values,
                    raw_audio_mask=raw_audio_mask,
                )

            self._validate_model_output(out)
            return self._postprocess_and_explain(out, input_ids, attention_mask, duration, transcript, t_start)
        except Exception as e:
            logger.exception(f"Inference failed | path={audio_path}")
            raise e

    # =========================================================================
    # XAI 분석 및 DetectionResult 생성
    # =========================================================================
    def _postprocess_and_explain(self, out, input_ids, attention_mask, duration, transcript, t_start) -> DetectionResult:
        prob_phishing = torch.softmax(out["logits_phishing"], dim=-1)[0, 1].item()
        prob_synthetic = torch.softmax(out["logits_synthetic"], dim=-1)[0, 1].item()

        attn_text = out["attn_text"][0].cpu().float().numpy()
        token_ids = input_ids[0].cpu().numpy()
        tokens_decoded = [tok.replace("##", "") for tok in self.tokenizer.convert_ids_to_tokens(token_ids)]
        valid_mask = attention_mask[0].cpu().numpy().astype(bool)

        risky = sorted(
            [(tokens_decoded[i], float(attn_text[i])) for i in range(len(tokens_decoded))
             if valid_mask[i] and tokens_decoded[i] not in ["[CLS]", "[SEP]", "[PAD]"]],
            key=lambda x: -x[1],
        )

        cross = out["attn_cross"].cpu().float()
        assert cross.dim() in [3,4], f"Unexpected attn_cross shape: {cross.shape}"
        if cross.dim() == 4:
            cross = cross.mean(dim=1)
        cross = cross[0]

        text_weights = torch.tensor(attn_text[valid_mask], dtype=torch.float32)
        text_weights = text_weights / (text_weights.sum() + 1e-8)
        audio_danger = (cross[valid_mask].T @ text_weights).numpy()

        hop_sec = duration / max(len(audio_danger), 1)
        if np.std(audio_danger) < 1e-5:
            logger.warning("audio_danger variance too small - skip segment extraction")
            segments = []
        else:
            threshold = float(np.percentile(audio_danger, 90))
            segments = self._extract_risky_segments(audio_danger, hop_sec, threshold)

        latency = time.time() - t_start
        logger.info(f"Inference done | latency={latency:.2f}s | prob_phishing={prob_phishing:.3f} | prob_synthetic={prob_synthetic:.3f}")

        return DetectionResult(
            is_phishing=prob_phishing > 0.5,
            is_synthetic=prob_synthetic > 0.5,
            prob_phishing=prob_phishing,
            prob_synthetic=prob_synthetic,
            top_risky_tokens=risky[:10],
            top_risky_segments=segments,
            transcript=transcript,
            audio_duration_sec=duration,
        )

    @staticmethod
    def _extract_risky_segments(danger: np.ndarray, hop_sec: float, threshold: float) -> List[Tuple[float, float, float]]:
        segments = []
        in_seg = False
        start_frame = 0
        for i, d in enumerate(danger):
            if d > threshold and not in_seg:
                in_seg = True
                start_frame = i
            elif d <= threshold and in_seg:
                in_seg = False
                segments.append((start_frame * hop_sec, i * hop_sec, float(danger[start_frame:i].max())))
        if in_seg:
            segments.append((start_frame * hop_sec, len(danger) * hop_sec, float(danger[start_frame:].max())))
        segments.sort(key=lambda x: -x[2])
        return segments


# ─────────────────────────────────────────────
# 4. 시각화 모듈
# ─────────────────────────────────────────────
class XAIVisualizer:
    @staticmethod
    def plot_token_importance(result: DetectionResult, save_path: Optional[str] = None):
        tokens = [t for t, _ in result.top_risky_tokens]
        scores = [s for _, s in result.top_risky_tokens]
        if not tokens:
            logger.warning("시각화할 토큰이 없습니다.")
            return

        fig, ax = plt.subplots(figsize=(max(8, len(tokens) * 0.8), 3))
        colors = plt.cm.YlOrRd(np.array(scores) / max(scores))
        ax.bar(range(len(tokens)), scores, color=colors)
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=30, ha="right", fontsize=10)
        ax.set_ylabel("Attention Weight (위험도)")
        ax.set_title("위험 토큰 중요도 — SACV-Net XAI", fontsize=13, fontweight="bold")
        sm = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(0, max(scores)))
        plt.colorbar(sm, ax=ax, shrink=0.8, label="위험도")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"토큰 중요도 저장 → {save_path}")
        else:
            plt.show()
        plt.close()

    @staticmethod
    def plot_audio_timeline(result: DetectionResult, save_path: Optional[str] = None):
        fig, ax = plt.subplots(figsize=(12, 2.5))
        duration = result.audio_duration_sec

        ax.barh(0, duration, height=0.4, color="#e8f4fd", edgecolor="#aaa")

        for start, end, score in result.top_risky_segments:
            alpha = min(1.0, score)
            ax.barh(0, end - start, left=start, height=0.4,
                    color="#e74c3c", alpha=alpha, edgecolor="none")
            ax.text((start + end) / 2, 0.28,
                    f"{start:.1f}s\n(score:{score:.2f})",
                    ha="center", va="center", fontsize=8, color="white", fontweight="bold")

        ax.set_xlim(0, duration)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.set_xlabel("시간 (초)")
        ax.set_title("딥페이크 의심 구간 — SACV-Net XAI", fontsize=13, fontweight="bold")

        real_patch = mpatches.Patch(color="#e8f4fd", label="정상 구간")
        fake_patch = mpatches.Patch(color="#e74c3c", label="딥페이크 의심 구간")
        ax.legend(handles=[real_patch, fake_patch], loc="upper right", fontsize=9)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"타임라인 저장 → {save_path}")
        else:
            plt.show()
        plt.close()

    @classmethod
    def visualize_all(cls, result: DetectionResult, out_dir: str = "xai_output"):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        cls.plot_token_importance(result, save_path=f"{out_dir}/token_importance.png")
        cls.plot_audio_timeline(result, save_path=f"{out_dir}/audio_timeline.png")
        print(result.explain())


# ─────────────────────────────────────────────
# 5. CLI 실행
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("="*50)
    print("SACV-Net 출력 형상 점검 (더미 입력)")
    print("="*50)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. 모델 인스턴스화 (더미로 빠르게 로드)
    print("[1] 모델 로드 중...")
    model = SACVNet(
        kobert_name="snunlp/KR-ELECTRA-discriminator",
        hubert_name="facebook/hubert-base-ls960"
    ).to(device)
    model.eval()

    # 2. 더미 입력 데이터 생성 (Batch Size = 2)
    B = 2
    L_text = 30       # 텍스트 토큰 길이
    L_audio_raw = 32000 # 2초 분량 오디오 (16kHz * 2)

    dummy_input_ids = torch.randint(0, 1000, (B, L_text)).to(device)
    dummy_attention_mask = torch.ones((B, L_text)).to(device)

    dummy_audio_values = torch.randn((B, L_audio_raw)).to(device)
    dummy_raw_audio_mask = torch.ones((B, L_audio_raw)).to(device)

    # 3. Forward Pass 실행
    print("[2] Forward Pass 실행 중...")
    with torch.no_grad():
        out = model(
            input_ids=dummy_input_ids,
            attention_mask=dummy_attention_mask,
            audio_values=dummy_audio_values,
            raw_audio_mask=dummy_raw_audio_mask
        )

    # 4. 검증 및 출력
    print("\n[3] 결과 텐서 Shape 확인:")
    for k, v in out.items():
        if hasattr(v, "shape"):
            print(f" - {k:<20}: {list(v.shape)}")

    # 예상되는 결과(Assertions)
    # L_audio_hidden은 대략 32000 / 320 = 100
    L_audio_hidden = out["attn_cross"].shape[-1]

    assert out["logits_phishing"].shape == (B, 2), "Phishing Logits Shape 오류!"
    assert out["attn_text"].shape == (B, L_text), "Text Attention Shape 오류!"
    assert out["attn_cross"].shape == (B, 8, L_text, L_audio_hidden), "Cross Attention Shape 오류!"

    print("\n모든 출력 텐서 형상 검증 통과")
    print("="*50)
