# DiT + DINO vs Cascade R-CNN PubLayNet 벤치마크 실험 기획서

작성일: 2026-11-13  
코드 반영일: 2026-11-18

## 1. 개요

DiT-B 백본과 neck을 고정하고 detector만 Cascade R-CNN(Detectron2)에서 DINO로 바꿨을 때, 무엇이 얼마나 달라지고 성능이 어떻게 변하는지 측정한다. 그 결과로 DINO 채택이 유효한지 판단하는 것이 목적이다.

**핵심 질문**

1. 같은 학습 조건(통제 비교)에서 detector 구조만 바꾸면 AP가 어떻게 달라지는가.
2. 각 detector의 공식 레시피(P)와 이 구조에서 실측한 최적 레시피(T)는 얼마나 다른가. DINO는 ViT 기반 R-CNN 구조에 이식한 형태라 P와 T의 차이가 더 클 것으로 예상한다(가설).
3. 차이가 난다면 DINO의 어느 구성요소(입력 level, encoder, DN, query 수)가 만드는가.

**현재 구조 (HEAD `d028c23`, CPU forward로 확인)**

DiT-B/16의 layer 3/5/7/11 출력은 모두 stride 16이다. 공유 pyramid가 이를 1×1 conv로 768→256 채널로 줄인 뒤 P2~P5(stride 4~32)로 만든다. 두 detector는 이 출력을 그대로 받는다. I/O를 공유하면서 DINO 입력은 upstream의 stride 8~64에서 4~32로 바뀌었다. 그 결과 encoder 토큰이 70,125개로 upstream 대비 약 4배가 되었다(800×1056 입력 기준).

```text
          ┌──────────────────────────────────────────────┐
          │ DiT-B/16 encoder · 85.8M                     │
          │ layer 3/5/7/11 출력, 모두 stride 16 · 768ch  │
          └──────────────────────┬───────────────────────┘
                                 ▼
          ┌──────────────────────────────────────────────┐
          │ 공유 pyramid · 1.58M                         │
          │ 1×1 conv 768→256 후 deconv/identity/maxpool  │
          │ P2~P5 · stride 4/8/16/32 · padding mask 전파 │
          └───────────┬──────────────────────┬───────────┘
                      ▼                      ▼
┌──────────────────────────────┐  ┌──────────────────────────────────────┐
│ Cascade R-CNN (Detectron2)   │  │ DINO (vendored IDEA)                 │
│ RPN + 3단계 cascade ROI head │  │ input_proj 1×1 conv + GN · 0.27M     │
│ anchor 32~256, 입력 P2~P5    │  │ deformable encoder 6층 · 토큰 70,125 │
│ NMS 후 이미지당 최대 100개   │  │ two-stage 상위 300 → decoder 6층 + DN│
│                              │  │ NMS 없음, 상위 300개 출력            │
│                              │  │ (I/O 공유로 입력 stride 8~64 → 4~32) │
└──────────────┬───────────────┘  └──────────────────┬───────────────────┘
               └──────────────────┬──────────────────┘
                                  ▼
          ┌──────────────────────────────────────────────────────┐
          │ 공통 출력: PubLayNet annotation 구조 JSON            │
          │ images(file_name) + annotations(bbox xywh, score)    │
          └──────────────────────────────────────────────────────┘
```

파라미터 수는 작업 사본에서 CPU forward로 센 값이다(DINO 포함 총 105.2M). Cascade head는 Detectron2가 없어 세지 않았다.

## 2. 실험 방향

레시피 출처(P 논문·공식값, T 실측 튜닝값)와 detector(Cascade, DINO)를 교차한 4개 arm이 중심이다. 여기에 구조 차이만 분리하는 통제 비교(A)와 ablation을 더한다.

### 2.1 사용 자원

| 항목 | 내용 |
| --- | --- |
| 코드 | `dit_layout_bench` (HEAD `d028c23`), vendored IDEA DINO, Detectron2(별도 설치) |
| 데이터 | PubLayNet, HF `jordanparker6/publaynet`. 원본 기준 train 335,703 / val 11,245장. HF 뷰어 수치는 일부 변환본이라 다운로드 후 실제 장수를 확인한다 |
| 사전학습 | `dit-base-224-p16-500k-62d53a.pth` (DiT-B) |
| 기록 | MLflow (sqlite). AP, AP50, AP75, AP small/medium/large, 카테고리별 AP는 이미 기록됨 |
| GPU | RunPod, sm80 이상(A100, H100, L40S, RTX 4090 등). 현재 Flash SDPA 강제 때문에 V100·T4는 제외 |

### 2.2 실험 arm

| Arm | 레시피 | 답하는 질문 |
| --- | --- | --- |
| R | DiT 논문 Cascade Mask R-CNN, box AP 94.5 (재학습하지 않음) | 참고 기준선 |
| C-P | DiT 공식 PubLayNet 설정 (프로젝트 제약 안에서) | Cascade 공식 레시피가 이 구조에서 내는 성능 |
| C-T | 탐색으로 찾은 값 | Cascade 실측 최적 |
| D-P | detrex DINO-ViTDet-Base 설정 (ViT 위 DINO 공식 레시피) | DINO 공식 레시피가 이식 구조에서 내는 성능 |
| D-T | 탐색으로 찾은 값 | DINO 실측 최적 |
| A-C / A-D | 두 detector 공통 조건 | 같은 조건에서 구조 차이만 |

P는 원 논문의 완전한 재현이 아니라 현재 구조로 옮긴 **source-recipe arm**이다. R 대비 C-P에는 neck, mask head, 증강, 구현체 등 여러 차이가 동시에 포함되므로 그 격차를 특정 단순화 하나의 비용으로 해석하지 않는다.

### 2.3 평가 프로토콜 (모든 arm 공통)

- val 전체 11,245장, 짧은 변 800 / 긴 변 1333
- 이미지당 검출 상한 100개. DINO는 `num_select=100`으로 맞춘다(현재 300 대 Cascade 100이라 DINO recall이 유리함)
- global batch 16 고정. GPU당 batch는 VRAM에 맞춘다
- 처리량·peak 메모리·latency는 같은 GPU 종류에서 측정한다. AP 비교와 latency 측정 모두 두 detector에 같은 `eval_amp` 값을 적용한다
- final arm은 최소 seed 3개를 권장한다. 예산 때문에 2개만 사용하면 탐색 결과로만 취급하고 통계적 우세를 주장하지 않는다
- 튜닝에는 공식 val을 쓰지 않는다. 원본 train에서 서로 겹치지 않는 screening train/validation을 만들고, 공식 val 11,245장은 final 평가에만 사용한다

### 2.4 결과 해석 규칙

| 통제 비교(A) | 공식/최적 레시피(P·T) | 결론 |
| --- | --- | --- |
| DINO 우세 | DINO 우세 | DINO 대체 유효 |
| Cascade 우세 | DINO 우세 | DINO는 전용 레시피가 있어야 유효 |
| DINO 우세 | Cascade 우세 | DINO 레시피 탐색 부족 가능성. T 탐색 확장 |
| Cascade 우세 | Cascade 우세 | DINO 대체 유효하지 않음 |

각 seed를 detector 간에 짝지어 평균·표준편차와 seed별 AP 차이를 함께 보고한다. 실험 전에 실용적으로 의미 있는 최소 AP 차이를 정하고, 반복 간 변동과 그 기준을 모두 넘을 때만 ‘우세’라고 쓴다. seed가 2개뿐이면 이 규칙은 후보 선별에만 사용한다. T−P 격차가 DINO에서 Cascade보다 일관되게 클 때만 ‘이식 구조라 source recipe가 맞지 않는다’는 가설을 지지한다고 해석한다.

## 3. 코드 수정 사항

구현 선택의 상세 근거, 실제 로직과 제약은 `IMPLEMENTATION_REPORT.md`에 기록한다.

2026-11-18 기준으로 실행 안전성과 공정 비교에 필요한 항목을 우선 반영했다. CPU forward 단위 테스트를 위해 모델 내부 CPU 분기는 유지하되, 공개 학습·추론 진입점은 CUDA가 아니면 데이터 검증과 MLflow run 생성 전에 중단한다. 아직 구현하지 않은 iteration 중간 checkpoint와 pyramid level 선택은 아래 표에 명시한다.

| # | 구분 | 항목 | 사유 | 대상 파일 |
| --- | --- | --- | --- | --- |
| 1 | 반영 | CUDA 필수 검사. CPU 지정이거나 CUDA가 없으면 ‘CUDA 필요’를 명시하고 중단. 데이터 검증과 MLflow 시작 전에 실행 | 공개 benchmark의 CPU 실행을 허용하지 않되 CPU 단위 테스트 경로는 보존 | `runtime.py`, `config.py`, `train.py`, `inference.py` |
| 2 | 반영 | DINO CUDA op 사전 확인. import 실패 시 `build_dino_ops.sh` 안내 후 중단 | MLflow run 생성 전 backend 의존성 확인 | `backends/dino.py`, `backends/__init__.py` |
| 3 | 반영 | AMP 실행 시 sm80 미만 GPU와 Flash SDPA 미지원 runtime을 조기 차단 | Flash 강제 경로가 실제 실행 가능한지 작은 FP16 SDPA로 확인 | `runtime.py` |
| 4 | 반영 | Cascade 모델 전체 gradient clipping (`cascade_rcnn.clip_max_norm`, 0이면 끔) | A arm과 C-P의 clipping 조건 통제 | `backends/cascade_rcnn.py`, YAML, `settings_validation.py` |
| 5 | 반영 | Cascade scheduler 선택 (`cascade_rcnn.lr_scheduler: multistep / cosine`) | C-P의 cosine과 A arm의 multistep을 설정으로 분리 | 위와 같음 |
| 6 | 반영 | DINO LR 이중 drop 방지. 기본 scheduler를 multistep으로, step에서 `epochs > 2 × lr_drop_epoch`이면 거부 | 의도하지 않은 11·22 epoch 이중 감소 방지 | DINO YAML, `settings_validation.py` |
| 7 | 반영 | train 처리량·peak GPU 메모리는 MLflow에 기록. 추론 end-to-end latency(p50·p95)와 처리량은 추론 실행 시 stderr에 출력 | 비용 모델과 detector 비교 지표 | `inference.py`, DINO engine, Cascade hook |
| 8 | 미반영 | iteration 단위 checkpoint와 partial-epoch resume | exact resume에는 sampler 위치와 scheduler 상태까지 함께 정의해야 함 | `_vendor/dino/main.py`, `backends/cascade_rcnn.py` |
| 9 | 미반영 | DINO 입력 level 선택 (`dino.pyramid_levels`, 기본 P2~P5) | pyramid 생성 단계부터 선택해야 DDP unused parameter를 피할 수 있음 | `models/pyramid.py`, `backends/dino.py`, `settings_validation.py` |
| 10 | 선택 | P arm용 crop 증강 (DETR식) | DiT와 detrex 공식 레시피 모두 crop 사용. 없으면 P는 ‘현재 코드 제약 안의 공식값’ | `backends/dino.py`, `backends/cascade_rcnn.py` |
| 11 | 선택 | layer-wise LR decay | T 탐색 확장. ViTDet은 0.7 사용 | `optim.py` |
| 12 | 선택 | two-stage에서 선택된 query의 level 분포 기록 | P2가 토큰의 75%라 후보가 편중되는지 확인(가설) | 분석용 hook |
| 13 | 반영 | 정확한 optimizer-step 예산 (`training.max_steps`, 0이면 epoch 전체) | D-P의 90k step을 epoch 반올림 없이 맞춤 | config, 두 backend, DINO engine |
| 14 | 반영 | screening split 분리와 annotation SHA-256 기록 | 튜닝의 공식 val 누출 방지와 데이터 재현성 확보 | `scripts/publaynet_subset.py`, `data.py`, `tracking.py` |

**문서 정리 (코드 동작 변화 없음)**

- README: CUDA op 빌드가 필요한 테스트 1개, GPU 요구사항(sm80), `epochs=24` 예시의 drop epoch
- THIRD_PARTY_NOTICES: upstream 대비 내용이 바뀐 파일 17개 중 11개에 변경 표시가 없음(Apache-2.0 §4(b))
- WORKFLOW `vendor/dino` 경로, `__version__`(0.1.0)과 pyproject(0.2.0) 불일치, `train.sh`의 GPU 1장 실행과 yaml 주석(2장 × 3) 불일치

**코드 수정 없이 `--options`로 가능한 것**: batch, epochs, LR 두 그룹, weight decay, warmup, DINO scheduler와 drop epoch, `dn_box_noise_scale`, `num_select`, `num_queries`, `use_dn`, `encoder_enabled`, `num_feature_levels=5`, `dit.pyramid_channels`, Cascade `lr_steps`·`anchor_sizes`. 실수는 `4.0e-4`처럼 써야 한다(PyYAML은 `4e-4`를 문자열로 읽음).

## 4. 하이퍼파라미터: 시작값과 다음 조치

P arm은 공식 설정값으로 시작하고, T arm은 아래 탐색 범위에서 단계적으로 좁힌다. 모든 arm은 global batch 16, AMP, drop_path 0.1, 입력 480~800 / 1333, 평가 `num_select=100`을 공통으로 쓴다.

### 4.1 시작값

| 키 | C-P (DiT 공식) | D-P (detrex DINO-ViTDet) | A (공통) | T 탐색 범위 |
| --- | --- | --- | --- | --- |
| 학습량 | `epochs=3` (≈62.9k step, 공식 60k) | `epochs=5`, `max_steps=90000` | `epochs=4` | 해당 P와 같은 optimizer-step 예산 |
| `detector_lr` | 4.0e-4 | 1e-4 | 1e-4 | DINO {1e-4, 2e-4}, Cascade {1e-4, 2e-4, 4e-4} |
| `backbone_lr` | 4.0e-4 (1.0배) | 1e-5 (0.1배) | 1e-5 | 배율 {0.1, 0.3, 1.0} |
| `weight_decay` | 0.05 | 1e-4 | 0.05 | {1e-4, 0.05} |
| warmup | 1000 iter, factor 0.01 | 없음 (`warmup_iters=0`) | 1000 iter, factor 0.001 | 고정 |
| LR 스케줄 | cosine (수정 #5) | 마지막 epoch 직전 ×0.1 (multistep `[E−1]`) | (E−1)/E에서 ×0.1 한 번. Cascade `lr_steps=[0.75]` | 고정 |
| gradient clip (전체 L2) | 1.0 (수정 #4) | 0.1 | 0.1 (Cascade는 수정 #4) | {0.1, 1.0} |
| `dn_box_noise_scale` | — | 1.0 (DINO 공식 학습 스크립트) | 0.4 (현재 기본) | {0.4, 1.0} |
| `num_queries` / `dn_number` | — | 900 / 100 | 300 / 100 | ablation에서 확인 |

D-P는 `max_steps=90000`으로 총 optimizer step을 맞춘다. 다만 현재 DINO scheduler와 평가·checkpoint 주기는 epoch 단위이므로 LR drop 위치는 가장 가까운 epoch 경계로 정하고 실제 step을 결과에 함께 기록한다. 두 P arm 모두 crop 증강과 원본 neck(FPN·P6, detrex는 P3~P6)이 없는 상태라는 점을 결과 표에 명시한다.

### 4.2 T 탐색 절차

1. **Probe (GPU별 수백 iter)**: img/s, peak 메모리, DDP 확장 효율을 잰다. 두 framework 모두 iteration당 시간을 로그로 출력하므로 수정 없이 가능하다.
2. **Screening**: `create_publaynet_tuning_subset()`으로 원본 train에서 서로 겹치지 않는 train 3만 / validation 2천장을 만들고 1 epoch씩 돌린다. 생성된 `subset-manifest.json`의 image ID와 MLflow에 기록된 annotation SHA-256을 보관한다. 공식 val은 이 단계에서 열지 않는다. 먼저 baseline을 seed 2개로 돌려 탐색 노이즈를 확인한다.
    - DINO 12 trial: ① backbone 배율 × wd(6) → ② lr × clip(4) → ③ DN noise(2)
    - Cascade 6 trial: lr × backbone 배율
3. **확인**: detector별 상위 2개를 full data 1 epoch로 다시 비교한다. 짧은 subset에서 이긴 설정이 긴 학습에서도 이긴다는 보장이 없기 때문이다.
4. **Final**: 고정된 P와 T를 공식 val에서 최소 seed 3개로 평가한다. 예산상 2개만 돌리면 결과를 잠정치로 표시한다.

축을 하나씩 고정하는 방식은 축 사이의 상호작용을 놓칠 수 있다. 비용 때문에 택한 절충이다.

### 4.3 결과에 따른 다음 조치

| 관찰 | 조치 |
| --- | --- |
| Probe에서 OOM | GPU당 batch를 낮추고 장수를 늘려 global 16 유지. 그래도 안 되면 VRAM 큰 GPU로 교체 |
| loss 발산, NaN | Cascade 4.0e-4 → 2.0e-4. DINO는 lr 절반, clip 0.1 유지 |
| 마지막 epoch에도 val AP가 상승 중 | 학습량 부족. epoch을 1~2 늘리고 drop 위치도 함께 옮김 |
| 중간 epoch부터 val AP 정체·하락 | 학습량 축소 또는 drop을 앞당김 |
| screening 차이가 노이즈 폭 이내 | 동률로 보고 비용이 낮거나 공식값에 가까운 쪽 선택 |
| T가 P보다 노이즈 폭 이상 우수 | T 레시피 채택. 어느 축이 차이를 만들었는지 기록 |
| backbone 배율 1.0이 가장 좋고 더 올릴 여지가 보임 | layer-wise decay(수정 #11) 검토 |
| DINO가 AP small에서만 뒤처짐 | ablation L0 vs L2(P2 효용), 256 vs 768ch를 우선 실행 |
| DINO가 전반적으로 뒤처지는데 encoder off와 비슷 | encoder 비용 대비 효과가 낮음. level 구성과 query 수 ablation 우선 |

## 5. Ablation

모든 ablation은 현재 구조(L0: P2~P5, 4 level)를 baseline으로 두고 한 가지씩만 바꾼다. 조건은 A arm 설정을 따르고, 비용을 줄이기 위해 full data 2 epoch·seed 1개로 상대 비교한다. 기대효과는 모두 검증할 가설이다.

### 5.1 DINO 입력 level 구성

| 변형 | DINO 입력 stride | encoder 토큰 (800×1056) | 달라지는 점 | 기대효과 / 답하는 질문 | 필요 작업 |
| --- | --- | --- | --- | --- | --- |
| L0 (baseline) | 4/8/16/32 | 70,125 | 없음 | 기준 | 없음 |
| L1 | 4/8/16/32 + 64 | 70,346 | P5에서 3×3 stride-2 conv로 level 추가 (+0.59M) | 큰 객체(Table·Figure) 수용 범위 확장. upstream 5scale과 같은 구성 | 설정만: `dino.num_feature_levels=5` (forward 확인함) |
| L2 | 8/16/32 + 64 | 약 17,546 | P2 제거, stride 64 추가 | upstream 4scale·detrex 방식. P2 효용 검증, encoder 비용 약 1/4로 RunPod 비용 절감 | 수정 #9 |
| L3 | 8/16/32 | 약 17,325 | P2 제거만 | 최소 구성. L2와 비교해 stride 64의 기여 분리 | 수정 #9 (설정만 3으로 바꾸면 `IndexError`, 확인함) |

P2는 encoder 토큰의 75%를 차지하지만, 실제 고해상도 정보가 아니라 stride 16 특징을 deconv로 4배 키운 것이다. L2·L3에서 AP가 유지되면 같은 성능을 더 싸게 얻는 구성이 된다.

### 5.2 DINO 구성요소 (모두 설정만으로 가능)

| 변형 | 달라지는 점 | 기대효과 / 답하는 질문 |
| --- | --- | --- |
| E0 | `encoder_enabled=false` (encoder 0층, two-stage·decoder·DN 유지) | encoder 7.69M의 기여와 비용. DiT 특징만으로 충분한지 |
| DN off | `use_dn=false` | denoising이 수렴 속도와 최종 AP에 주는 효과 |
| Q100 | `num_queries=100` (기본 300) | 문서당 객체 수 대비 query 과잉 여부. 먼저 train.json에서 이미지당 최대 객체 수 확인 |
| Noise | `dn_box_noise_scale` 0.4 vs 1.0 | DN 난이도가 문서 레이아웃에 주는 영향 |

### 5.3 공유 neck·Cascade (설정만으로 가능)

| 변형 | 달라지는 점 | 기대효과 / 답하는 질문 |
| --- | --- | --- |
| C768 | `dit.pyramid_channels=768` (두 detector 모두) | TODO의 AP-small 비교. 256ch 축소가 작은 객체 성능을 잃는지. legacy와는 projection 유무가 달라 완전히 같지는 않음 |
| Anchor | Cascade `anchor_sizes` [32…256] vs [64…512] | 큰 문서 요소에 대한 RPN recall. DiT 공식은 P6까지 32~512 |

실행 우선순위는 A arm과 P·T 결과로 정한다(4.3). 기본 순서는 L1(수정 없음) → E0 → L2·L3 → 나머지다.

## 6. 일정·비용과 RunPod 운영

seed 3개 기준 전체 계획의 학습량은 약 31.3M장이다. 비용은 probe로 잰 처리량 X(GPU 1장 img/s)에 따라 정해지며, `31.3M ÷ (X × 3600) × 시간당 단가`로 계산한다. X는 임의로 추정하지 않는다.

```text
0 준비          반영 코드 검증, 미반영 항목 결정, DINO op 빌드
   ◆ G0         CPU 계약 테스트 통과
1 데이터·probe  CPU pod에서 데이터 변환, GPU별 img/s·메모리 측정
   ◆ G1         데이터 장수 확인, GPU 종류·GPU당 batch 확정
2 Screening     subset 3만/2천장, 노이즈 폭 측정, DINO 12·Cascade 6 trial
   ◆ G2         detector별 상위 2개 설정 선정
3 확인          상위 2개 × 2 detector, full data 1 epoch
   ◆ G3         T 레시피 확정
4 Final         C-P·C-T·D-P·D-T·A-C·A-D, seed 3
   ◆ G4         해석 규칙(2.4) 적용, ablation 우선순위 결정
5 Ablation      L1 → E0 → L2·L3 → 나머지, 2 epoch·seed 1
6 분석          DINO 채택 판단, 성능 대비 비용 정리
```

날짜는 GPU 선택과 처리량이 정해진 뒤 붙인다. gate를 통과하지 못하면 그 단계에서 원인을 찾고 다시 돌린다.

### 6.1 단계별 학습량 (train 335,703장 가정)

| 단계 | 구성 | 학습량 (장) |
| --- | --- | --- |
| Screening | 18 trial × 3만장 | 0.54M |
| 확인 | 4 run × 1 epoch | 1.34M |
| Final P·T | C-P·C-T 3 epoch, D-P·D-T 90k step, seed 3 | 14.68M |
| A arm | A-C·A-D 4 epoch, seed 3 | 8.06M |
| Ablation | 10 run × 2 epoch | 6.71M |
| **합계** | | **약 31.3M** |

```text
비용(USD) = 학습 장수 / (X × 3600) × GPU 시간당 단가
```

GPU N장으로 돌리면 시간은 1/N에 가까워지고 비용은 확장 효율만큼 늘어난다. 평가(val 11,245장 × 횟수)는 별도다.

### 6.2 GPU 후보 (sm80 이상)

| GPU | VRAM | Community $/h | Secure $/h | 100만 장당 $ (Community) |
| --- | --- | --- | --- | --- |
| H100 SXM | 80GB | 2.69 | 3.99 | 747 ÷ X |
| H100 PCIe | 80GB | 1.99 | 2.89 | 553 ÷ X |
| A100 SXM | 80GB | 1.39 | 1.79 | 386 ÷ X |
| A100 PCIe | 80GB | 1.19 | 1.79 | 331 ÷ X |
| L40S | 48GB | 0.79 | 변동 | 219 ÷ X |
| RTX 4090 | 24GB | 0.34 | 변동 | 94 ÷ X |

요금 출처: [RunPod pricing](https://www.runpod.io/gpu-instance/pricing), [RunPod landing pricing](https://landing.runpod.io/gpu-instance/pricing), [Hackceleration](https://www.hackceleration.com/labs/runpod-pricing) (2026-11-13 조회). Secure 요금은 최근 인상 보도가 있어([UsagePricing](https://www.usagepricing.com/blueprint/activity/runpod-2026-10-15-secure-cloud-second-hike)) 대여 시점에 다시 확인한다. GPU는 ‘단가 ÷ 측정 img/s’가 가장 낮은 것을 고른다. 24GB 카드는 GPU당 batch가 작아 장수와 통신 부담이 늘어난다.

### 6.3 운영 리스크

| 리스크 | 대응 |
| --- | --- |
| Community Cloud 머신이 오프라인이 될 수 있음. 현재 코드는 epoch 끝에만 저장해 최대 1 epoch(DINO 약 21k iter) 손실 | probe·screening은 Community, final은 Secure. 또는 수정 #8 후 Community 사용 |
| HF 데이터 변환은 CPU 작업(원본 tar 약 96GB) | CPU pod에서 network volume에 한 번 만들고 재사용 |
| pod 종료 시 결과 유실 | MLflow sqlite와 `weights/`를 network volume에 둠 |
| GPU 종류를 섞으면 처리량·latency 비교가 무의미 | final과 latency 측정은 같은 GPU 종류 |

**비용 절감 선택지**: ablation을 1 epoch으로(−3.36M), A arm seed 1개(−2.69M). L2가 L0과 같은 AP를 내면 이후 DINO run에 L2를 쓰는 방안도 있다(encoder 토큰 약 1/4).

## 7. 결정 필요 사항과 근거 자료

아래 8가지가 정해져야 0단계(코드 수정)를 시작할 수 있다.

- [ ] sm80 미만 GPU 대응: AMP 시 조기 차단 vs Flash+mem-efficient 허용 (수정 #3)
- [ ] D-P 기준: detrex DINO-ViTDet(제안) / DINO 원본 R50 / 둘 다
- [ ] P arm crop 증강 구현 여부 (수정 #10)
- [x] D-P 학습량: `max_steps=90000`; scheduler drop은 가장 가까운 epoch 경계에 배치
- [ ] A arm 공통 epoch과 clip 값 (제안: 4 epoch, clip 0.1)
- [ ] L2·L3용 level 선택 기능 구현 여부 (수정 #9)
- [ ] 예산 상한(USD)과 seed 수. probe의 X와 함께 screening 규모를 역산한다
- [ ] R 기준선 비교 포함 여부. 포함 시 다운로드한 val이 원본 11,245장과 같은지 먼저 확인

### 근거 자료

- [microsoft/unilm DiT](https://github.com/microsoft/unilm/tree/master/dit): PubLayNet Cascade 설정(`publaynet_configs/`), optimizer(`ditod/mytrainer.py`), neck(`ditod/backbone.py`), 결과표
- [IDEA-Research/DINO](https://github.com/IDEA-Research/DINO): `main.py` scheduler 분기, `config/DINO/DINO_4scale.py`·`DINO_5scale.py`, `scripts/DINO_train_dist.sh`
- [IDEA-Research/detrex DINO](https://github.com/IDEA-Research/detrex/tree/main/projects/dino): `configs/dino-vitdet/dino_vitdet_base_4scale_12ep.py`, `configs/models/dino_vitdet.py`, README(COCO box AP 50.2)
- [Detectron2](https://github.com/facebookresearch/detectron2): `config/defaults.py`(검출 상한 100), `engine/train_loop.py`(AMPTrainer), `solver/build.py`(clipping)
- [Detectron2 ViTDet](https://github.com/facebookresearch/detectron2/tree/main/projects/ViTDet): `mask_rcnn_vitdet_b_100ep.py`(layer decay 0.7), `configs/common/optim.py`(wd 0.1)
- [PubLayNet 데이터 카드](https://huggingface.co/datasets/creative-graphic-design/PubLayNet/blame/main/README.md), [jordanparker6/publaynet parquet 변환본](https://huggingface.co/datasets/jordanparker6/publaynet/tree/refs%2Fconvert%2Fparquet/default)
- [PyTorch 2 SDPA 블로그](https://pytorch.org/?p=1236): Flash는 sm80 이상
- 프로젝트 git 이력: `00253ff`(공유 pyramid 도입), `8f2607d`(scheduler 통합), `fcbd8b6`(768→256 선행 축소, Flash 강제)
