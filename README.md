# CLIP Open Source Analysis

## 1. 프로젝트 개요
OpenAI의 CLIP(Contrastive Language–Image Pre-training) 오픈소스를 대상으로 모델 구조, 핵심 소스 코드 및 수학적 연산을 분석한 프로젝트입니다. Google Colab에서 사전학습 모델을 실행하고 이론적 계산과 실제 연산 결과를 비교합니다.

- 활동 기간: 2026.11.12. ~ 2026.12.06.
- 분석 대상: RN50, ViT-B/32

## 2. 주요 분석 내용

| 구분 | 분석 내용 |
|---|---|
| Source Code | GitHub 저장소 구조 및 주요 클래스·함수 분석 |
| Modified ResNet | Bottleneck, Residual Connection, 파라미터 및 텐서 크기 계산 |
| Attention | Attention Pooling, QKV 및 Scaled Dot-Product Attention |
| Transformer | Layer Normalization, QuickGELU, Residual Attention Block |
| Vision Transformer | Patch Embedding, CLS Token, Positional Embedding |
| Text Encoder | Token Embedding, Causal Mask, EOT Token |
| Feature Similarity | L2 Normalization, Cosine Similarity, Logit Scale |
| Contrastive Learning | 양방향 Cross-Entropy Loss 수식 검증 |
| Zero-shot Classification | 실제 이미지와 텍스트 간 유사도를 활용한 분류 실습 |

## 3. 모델 구조

```mermaid
flowchart TD
    A[Image] --> B[Image Encoder: ResNet or ViT]
    C[Text] --> D[Text Transformer]
    B --> E[Image Embedding]
    D --> F[Text Embedding]
    E --> G[L2 Normalization]
    F --> H[L2 Normalization]
    G --> I[Cosine Similarity]
    H --> I
    I --> J[Scaled Logits]
```

## 4. 실습 환경
- Google Colab
- Python / PyTorch / Torchvision
- OpenAI CLIP
- NumPy / Matplotlib / Pillow

## 5. 실행 방법
1. `CLIP_Analysis.ipynb` 파일을 Google Colab에서 엽니다.
2. 런타임을 설정합니다. GPU 사용을 권장하며 CPU 실행도 가능합니다.
3. 셀을 순서대로 실행하여 모델 구조, 텐서 크기, 수식 검증 및 분류 결과를 확인합니다.

## 6. 실습 파일
- `CLIP_Analysis.ipynb`: 모델 구조 분석, 수식 검증 및 추론 실습

Contrastive Learning 실습은 가상 특징 벡터를 활용한 손실 함수 검증이며, CLIP 전체 사전학습을 재현하는 실험은 아닙니다.

## 7. 참고 자료
- [OpenAI CLIP 공식 GitHub](https://github.com/openai/CLIP)
- [Learning Transferable Visual Models From Natural Language Supervision (ICML 2021)](https://proceedings.mlr.press/v139/radford21a.html)
- 원본 CLIP 코드 라이선스: MIT License
