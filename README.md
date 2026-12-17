# DiT Layout Bench: DINO / Cascade R-CNN

PubLayNet 문서 레이아웃 검출을 위해 하나의 clean-room DiT-base backbone과
P2/P3/P4/P5 feature pyramid를 공유하고, detector만 DINO 또는 Cascade R-CNN으로
교체해 비교하는 연구용 프로젝트다.

```text
RGB image + COCO target
          │
          ▼
clean-room DiT-base/16
  └─ transformer layer 3/5/7/11 feature
          │
          ▼
shared 256-channel P2/P3/P4/P5 (stride 4/8/16/32)
          ├─ DINO
          └─ Cascade R-CNN
```

두 backend는 같은 PubLayNet category, 입력 전처리, backbone checkpoint loader,
optimizer parameter group, prediction JSON 형식과 MLflow 기록 계약을 사용한다.

학습과 추론 시에는 한 backend만 lazy import한다.

## 지원 범위

| 항목 | DINO | Cascade R-CNN |
|---|---|---|
| 단일 GPU 학습·추론 | 지원 | 지원 |
| 로컬 multi-GPU DDP (`--devices`) | 지원 | 지원 |
| FP16 AMP | 지원 | 지원 |
| DiT activation checkpointing | 지원 | 지원 |
| 추가 runtime 의존성 | vendored deformable-attention CUDA op | PyTorch/CUDA 호환 Detectron2 |

학습과 추론 공개 진입점은 CUDA 전용이며, backend 의존성을 MLflow run 생성 전에
검사한다. BF16은 vendored deformable-attention op 검증 범위에 포함되지 않아 현재
설정으로 노출하지 않는다. DiT attention은 CUDA FP16에서 PyTorch Flash SDPA backend를
강제하므로 AMP 실행은 sm80 이상 GPU와 실제 Flash SDPA kernel을 요구한다.

## 설치

Python 3.10 이상과 PyTorch 2.3 이상이 필요하다. 의존성을 editable mode로 설치한다.

```bash
cd /path/to/dino_dit
python -m pip install -e .
```

DINO를 사용하는 경우 현재 PyTorch/CUDA 환경에서 vendored multi-scale deformable attention extension을 빌드한다.

```bash
bash scripts/build_dino_ops.sh
```

Cascade R-CNN을 사용하는 경우 현재 PyTorch/CUDA ABI와 맞는 Detectron2를 별도로
설치해야 한다. Detectron2는 `requirements.txt`나 `pyproject.toml`에서 임의 버전으로
고정하지 않는다. Cascade R-CNN만 실행한다면 DINO CUDA op 빌드는 필요하지 않다.

## PubLayNet 데이터

Hugging Face PubLayNet을 다음 명령으로 내려받아 COCO layout으로 변환할 수 있다.

```bash
python scripts/download_from_huggingface.py --output-dir publaynet
```

이미 준비한 PubLayNet을 사용하는 경우에도 다음 layout을 따라야 한다.

```text
publaynet/
├── train/
│   └── *.jpg
├── val/
│   └── *.jpg
└── annotations/
    ├── train.json
    └── val.json
```

학습 시작 시 두 split의 디렉터리와 annotation을 검사한다. category mapping은
아래 값과 정확히 일치해야 한다.

| category_id | name |
|---:|---|
| 1 | Text |
| 2 | Title |
| 3 | List |
| 4 | Table |
| 5 | Figure |

중복 image ID, 존재하지 않는 image/category를 참조하는 annotation, 잘못된 COCO
root도 실행 전에 거부한다.

## DiT pretrained checkpoint

새 학습에는 `paths.pretrained` 또는 `--pretrained`로 self-supervised DiT-base/16
checkpoint 파일을 전달해야 한다. DINO와 Cascade 모두 동일한 loader를 사용한다.

loader는 다음을 수행한다.

- legacy UniLM checkpoint metadata를 PyTorch safe loader로 읽는다.
- prefix를 정규화하고 encoder key와 tensor shape를 검사한다.
- 입력 해상도가 달라지면 absolute position embedding을 bicubic 보간한다.
- checkpoint 절대 경로, SHA-256과 loaded/missing/unexpected/shape-mismatch 수를
  출력한다.
- 필수 encoder parameter가 누락되면 학습을 중단한다.

Pyramid와 detector head는 새로 초기화된다. `--resume`을 사용하면 full detector
checkpoint를 복원하므로 pretrained checkpoint는 다시 읽지 않는다.

## 설정 파일

실험용 전체 설정은 다음 두 파일에서 시작한다.

- `configs/dino_train.yaml`
- `configs/cascade_rcnn_train.yaml`

코드에 포함된 backend별 기본값은 다음 package resource에 있다.

- `src/dit_layout_bench/resources/dino.yaml`
- `src/dit_layout_bench/resources/cascade_rcnn.yaml`

설정 우선순위는 다음과 같다.

```text
backend 기본 YAML → --config YAML → --options KEY=VALUE → 전용 CLI flag
```

알 수 없는 key, 기본값과 타입이 다른 값, 선택한 `--detector`와 config의
`run.detector`가 다른 경우는 거부한다.

새 실험은 해당 backend config를 복사해 버전 관리하고, 일회성 변경에만 `--options`를 사용하는 것을 권장한다.

```bash
python train.py \
  --config configs/dino_train.yaml \
  --options training.epochs=24 dino.num_queries=500
```

주요 공통 section은 다음과 같다.

- `run`: detector, device, seed, process당 DataLoader worker 수, train/eval AMP
- `paths`: PubLayNet, output, checkpoint, pretrained 경로
- `input`: resize, normalization, horizontal flip
- `training`: global batch, epoch 또는 exact `max_steps`, LR, weight decay, warmup, 평가 주기
- `dit`: drop path, activation checkpointing, pyramid channel 수
- `tracking`: MLflow URI, experiment/run 이름, logging 주기
- `dino` 또는 `cascade_rcnn`: 선택한 detector 전용 설정

## 학습

config 파일의 경로를 실제 데이터와 checkpoint 위치에 맞게 수정한 뒤 실행한다.

```bash
# DINO 단일 GPU
python train.py --config configs/dino_train.yaml

# Cascade R-CNN 단일 GPU
python train.py --config configs/cascade_rcnn_train.yaml
```

config를 수정하지 않고 CLI로 필수 경로를 전달할 수도 있다.

```bash
python train.py \
  --detector dino \
  --data-root /data/publaynet \
  --output-dir outputs/dino-fpn256 \
  --weights-dir outputs/dino-fpn256/weights \
  --pretrained /weights/dit-base-224-p16-500k-62d53a.pth \
  --batch-size 2 \
  --amp --eval-amp
```

`--max-steps 90000`처럼 optimizer-step 상한을 지정하면 두 backend 모두 해당 step에서
종료한다. `0`은 설정한 epoch 전체를 사용한다. DINO의 LR scheduler와 checkpoint는
여전히 epoch 경계에서 진행되므로 partial-epoch exact resume는 지원하지 않는다.

### DINO encoder ablation
- 일반적인 decoder-only detector가 아니라 DINO encoder layer의 기여만 비교하는 ablation
- `dino.encoder_enabled`로 DINO의 deformable encoder layer를 ON/OFF
  - default: `true`
  - `true`이면 `dino.enc_layers`에 지정한 layer 수를 사용
  - `false`이면 런타임 layer 수를 0으로 전달해 encoder를 identity로 만듦
- deformable encoder layer 사용 이유
  - 일반적인 self-attention은 모든 토큰이 다른 모든 토큰을 보기 때문에 연산량이 많아지게 되는데, 이를 효율적인 연산을 가능하도록 하기 위해서 적용하게 됨
  - 층 별 계산된 정보를 섞어 다양한 해상도에 대한 견고성을 끌어낼 수 있으며, 기준점에 대해서 샘플링을 진행하기 때문에 학습 시 수렴 속도가 빨라짐

```bash
python train.py \
  --config configs/dino_train.yaml \
  --output-dir outputs/dino-encoder-off \
  --weights-dir outputs/dino-encoder-off/weights \
  --options dino.encoder_enabled=false
```

- 이 모드는 `two_stage_type=standard`를 유지하므로 raw P2~P5 memory에서 수행하는 top-k proposal 선택, deformable decoder, denoising과 Hungarian matching은 그대로 동작함 
- `encoder_enabled`가 ON/OFF로 지정됨에 따라 모델의 parameter 구성이 달라지게 되기 때문에 서로의 checkpoint를 사용할 수 없음에 유의  
- `two_stage_type`: decoder 초기 query를 만드는 방식
  - `no`: 학습되는 고정 anchor(`refpoint_embed`)와 content query 사용
  - `standard`: encoder memory의 모든 token을 proposal로 보고 class score 상위 `num_queries`개를 초기 reference box로 선택 (content query는 학습 embedding, 즉 DINO의 mixed query selection)
  - vendored 코드는 이 두 값만 허용하며, 본 프로젝트는 `DINO_4scale.py`의
    `standard`로 고정되어 있다 (`--options`로 변경 불가)



### 로컬 multi-GPU DDP

GPU ID를 두 개 이상 지정하면 `train.py`가 선택한 GPU마다 process를 하나씩
생성함

```bash
python train.py --devices 0,1 --config configs/dino_train.yaml
python train.py --devices 2,3 --config configs/cascade_rcnn_train.yaml
```

- `--devices`의 ID는 부모 process에서 PyTorch에 보이는 CUDA device 기준
  - 부모는 `torch.multiprocessing.spawn`으로 process를 만들고 각 process에 rank, world size와 선택 GPU를 직접 전달함
  - 각 child는 전달받은 값으로 `torch.distributed` NCCL process group을 생성하고 종료 시 해제

- `training.batch_size`와 `--batch-size`는 항상 global batch
  - ex) global batch=6이고 설정 device가 2개이면 GPU당 batch는 3
- `run.num_workers`는 process당 값
- GPU 하나만 지정하면 DDP를 만들지 않고 해당 device에서 실행
  ```bash
  python train.py --devices 2 --config configs/dino_train.yaml
  python train.py --devices 2 --config configs/cascade_rcnn_train.yaml
  ```

- checkpoint, config, log와 MLflow run은 global rank 0만 기록함
- 평가 prediction과 loss 통계는 모든 rank에서 수집
- 재개할 때 GPU 수는 달라져도 됨. 조건은 [학습 재개](#학습-재개) 참고

### step에 대한 checkpoint 저장 주기 설정
- PubLayNet은 디바이스에 따라 epoch당 iteration이 많아지기 쉬움
  - Colab에서 G4를 사용하면 batch 6이 최적
  - 이 경우 epoch은 **50,000+**의 iterations를 가짐
- epoch 단위 저장만으로는 중간에 끊기면 그 epoch을 처음부터 다시 학습해야 하는 경우가 발생해 컴퓨팅 시간이 낭비되는 문제가 있음
- 이를 최소화하는 목적으로 지정된 step마다 학습 상태를 저장하고, 이전에 중단된 지점으로부터 최대한 가까운 과거시점의 step부터 재개할 수 있게 함
```bash
python train.py --config configs/dino_train.yaml --resume-step --options training.save_every_steps=1000
```
- 현재는 우선 DINO에 대해서만 적용되어있음
- `--options`로 세부 설정을 조작해야 함(아직 테스팅 필요)
  - `--options training.save_every_steps=1000`과 같이 지정하며, 이를 지정하게 되면 epoch 기준으로 지정된 iter에 도달했을 때 그 시점에서의 학습 상태를 저장함
  - epoch이 완료되는 시점에는 지정 step과 무관하게 저장됨
    - epoch이 완료되면 그 시점에서는 `recent.pth`와 `recent-step.pth`는 동일한 내용을 갖게 됨.
  - default: 0, 이 경우는 epoch 기준 checkpoint 저장만 진행됨.
  
### 학습 재개

```bash
python train.py --config configs/dino_train.yaml --resume
python train.py --config configs/cascade_rcnn_train.yaml --resume
```
- 실행 시 `--resume`을 명시하면 yaml에서 지정된 `recent.pth` 경로에 실제 파일이 있는지 확인하고 학습을 재개
  - model, optimizer, LR scheduler, AMP 활성화 시 scaler와 완료된 epoch/iteration 상태를 복원함
  - DINO는 지금까지의 최고 mAP도 복원함. 재개 후 평가 결과가 이전 최고값보다 높을 때만 `best_*.pth`가 갱신됨
- step으로 저장된 것이 최근 것이라면 `--resume` 대신 `--resume-step`을 사용할 수 있으며(DINO만 해당), 마찬가지로 yaml에 지정된 `recent-step.pth` 경로에 파일 존재 여부를 확인해 학습을 재개함
  - step 저장(`training.save_every_steps`)을 켠 학습이라면 `recent-step.pth`가 항상 최신이므로 `--resume-step`을 사용하면 됨
- epoch 경계에서 재개하면 GPU 수, batch, gradient accumulation을 바꿔도 됨
- DINO를 epoch 중간에서 재개하려면 아래 세 값이 저장 시점과 같아야 함. 다르면 오류를 내고 멈춤
  - `run.seed`: 중단된 epoch의 sample 순서를 정함
  - global batch(`training.batch_size`)
  - epoch당 step 수: global batch가 같아도 GPU 수에 따라 마지막 padding 때문에 최대 1 차이 날 수 있음
- GPU 수, GPU당 batch, `dino.gradient_accumulation_steps`는 epoch 중간에서도 바꿀 수 있음
  - 학습 sampler는 GPU 수와 관계없이 `seed + epoch`로 순서를 정하고, 각 GPU에 이미지를 번갈아 나눠 줌
  - 그래서 모든 GPU의 k번째 batch를 합치면 GPU 수와 무관하게 같은 이미지 묶음이 됨
  - 재개 시에는 이미 학습한 batch를 이미지 로딩 전에 건너뜀

#### 저장되는 checkpoint (DINO)

| 파일 | 저장 시점 | 내용 | 용도 |
|---|---|---|---|
| `recent.pth` | 평가가 끝난 epoch마다 | model(EMA 포함), optimizer, LR scheduler, scaler, epoch, 다음 step 위치, 최고 mAP, 실행 인자 | `--resume`, 추론 |
| `recent-step.pth` | `training.save_every_steps` step마다와 epoch 끝마다(평가 후) | `recent.pth`와 같음 | `--resume-step`, 추론 |
| `best_regular.pth` | 평가 mAP가 지금까지 최고일 때 | model, epoch, 실행 인자 | 추론 |
| `best_ema.pth` | `dino.use_ema: true`이고 EMA 평가 mAP가 최고일 때 | model(EMA weight), epoch, 실행 인자 | 추론 |

- best 파일에는 optimizer 상태가 없으므로 학습 재개에는 쓸 수 없음
  - 재개는 항상 `recent*.pth`로 함
  - AdamW 상태(parameter 수의 2배)를 빼서, 크기가 recent 파일의 약 1/3임
- EMA를 쓰면 regular와 EMA가 하나의 최고값을 두고 비교됨(원본 DINO 동작)
- 모든 파일은 임시 파일에 쓴 뒤 교체하므로, 저장 중 중단되어도 이전 파일이 남음

#### gradient accumulation
- 학습 환경(ex: Colab, runpod)이 바뀌어 GPU 수나 GPU 메모리가 달라져도 최대한 같은 global batch로 학습을 이어가기 위해 적용함
- DINO에만 적용되어 있고, Cascade R-CNN은 추후 추가 예정(26/12/14 기준)
- `--options`로 지정
  ```bash
  python train.py \
    ...
    --options dino.gradient_accumulation_steps=2
    ...
  ```
  - GPU당 batch를 지정한 값만큼의 micro-batch로 균일하게 나눠 forward/backward하고, optimizer step은 한 번만 진행함
  - default: 1 (나누지 않음. 같은 학습 경로를 micro-batch 1개로 실행)
- 조건: GPU당 batch(`training.batch_size` ÷ GPU 수)가 이 값으로 나누어떨어져야 함
  - 학습 process를 띄우기 전에 검사함
  - ex) global batch 6, accumulation 2인 경우
    - GPU 1장: GPU당 6 → 6 ÷ 2 = 3장씩 처리, 허용
    - GPU 2장: GPU당 3 → 3 ÷ 2 = 1.5, 정수로 나누어떨어지지 않아 거부됨
- micro-batch로 나눠도 결과가 같게 유지되는 것
  - loss 분모(box 수)는 모든 GPU의 global batch 기준
  - denoising query 배치(padding 크기, group 수)는 모든 GPU 중 이미지당 최대 box 수 기준
  - 그래서 micro-batch gradient의 합은 나누지 않은 global batch의 gradient와 같고, GPU 수가 바뀌어도 같은 기준이 유지됨
  - warmup, max_steps, 지표 기록, checkpoint 주기는 optimizer step 기준이라 accumulation과 무관함
- multi-GPU(DDP)에서 accumulation > 1이면
  - 마지막 micro-batch를 제외한 backward는 GPU 간 gradient 동기화를 생략하고, step마다 한 번만 동기화함
  - 이 경우 `dino.ddp_static_graph`는 자동으로 꺼짐
    - static graph와 함께 쓰면 PyTorch가 첫 iteration에서 내부 오류가 발생하기 때문에 이를 방지하기 위함
    - DiT의 activation checkpoint는 static graph 없이도 동작함
  - 실제로 적용된 값은 로그의 `DDP static_graph: ...`에서 확인 가능
- 재개 시 accumulation 값은 바꿔도 됨(epoch 중간 포함). 조건은 [학습 재개](#학습-재개) 참고
- 한계: GPU 수가 바뀌면 학습 조건은 같지만 결과까지 동일함을 보장하지 않음
  - 미미한 차이이지만 사용 시 감안해야할 부분이므로 명시함.
  - 이미지 padding은 한 batch 안의 이미지는 그중 가장 큰 이미지 크기에 맞춰 빈 영역을 채우는 역할을 하는데, DiT encoder는 이 빈 영역도 입력으로 보기 때문에 padding 크기가 달라지면 encoder 출력도 조금 달라짐
    - ex) global batch 6
      - GPU 1장: 6장 모두 그중 가장 큰 이미지 크기에 맞춰 padding
      - GPU 2장: 각 batch에서 가장 큰 이미지에 맞춰 padding, 작은 이미지끼리 모인 쪽은 빈 영역이 줄어듦.
  - 데이터 증강(좌우 반전, 크기 선택), denoising noise, DiT drop path 등의 난수에 대한 진행 상태는 저장하지 않음
    - 재개하면 난수열이 seed부터 다시 시작되어 끊기지 않고 학습한 경우와 결과가 조금 달라짐
    - GPU마다 난수열이 따로 있기 때문에 GPU 수가 바뀌면 저장한 상태를 옮길 수 없어 저장하지 않음

## 추론

- 학습한 detector 가중치로 이미지의 layout box를 예측하고, 결과를 COCO detection 결과 형식의 JSON으로 저장함
- `inference.py`를 사용하는데, `inference.py` 자체는 추론 결과만을 산출하도록 되어있기 때문에 정답 annotation을 필요로 하지 않음

### Usage
- 이미지 한 장에 대한 추론  
  결과 JSON은 page.jpg가 있는 디렉토리에 저장됨
  ```bash
  python inference.py \
    --config configs/dino_train.yaml \
    --checkpoint weights/recent.pth \
    --images ./images/page.png
  ```
- 이미지 여러 장에 대한 추론  
  이미지 폴더 경로를 입력받은 경우, 그 폴더와 같은 위치에 결과 JSON이 저장되므로 이 JSON과 이미지 폴더가 pair로 관리가 용이하도록 구성해야 함
  ```bash
  python inference.py \
    --config configs/dino_train.yaml \
    --checkpoint weights/best_regular.pth \
    --images ./images/
  ```

### 인자

| 인자 | 설명 |
|---|---|
| `--checkpoint` | **필수.** 사용할 detector checkpoint 파일 경로. 학습이 저장한 `*.pth`의 경로를 지정한다. 파일을 로드하면 그 안의 `model` 항목을 읽는다. |
| `--config` | 그 checkpoint를 학습할 때 쓴 YAML. 모델 구조(예: `dino.encoder_enabled`, `dit.pyramid_channels`)와 입력 크기를 이 YAML로 만들기 때문에, 학습 때와 다르면 오류가 발생하거나 다른 입력 조건으로 추론된다. |
| `--images` | **필수.** 추론할 이미지. 경로가 이미지 확장자(BMP, JPEG/JPG, PNG, TIFF/TIF, WebP)로 끝나면 그 이미지 한 장을, 그렇지 않으면 그 경로를 디렉터리로 보고 바로 아래의 이미지를 전부 읽는다. 하위 디렉터리는 읽지 않는다. |
| `--score-threshold` | score가 이 값 이상인 box만 출력한다. 생략하면 YAML의 `dino.score_threshold` 또는 `cascade_rcnn.score_threshold`(기본 0.5)를 쓴다. |
| `--json-output` | 결과 JSON을 저장할 파일. 생략하면 `--images`와 같은 위치의 `result.json`에 저장한다. `--images ./images/`이면 `./result.json`, `--images ./images/page.png`이면 `./images/result.json`이다. |
| `--draw-boxes-to` | 입력 이미지마다 예측 box를 그린 사본을 이 디렉터리에 **입력 파일과 같은 이름으로** 저장한다. box는 category별 색으로 그리고, box 왼쪽 위에 `<category 이름> <score>` 라벨을 붙인다. 원본을 덮어쓰지 않도록 입력 이미지 디렉터리와 같은 디렉터리를 지정하면 경고문을 출력하고 실행을 멈춘다. 생략하면 이미지를 만들지 않는다. |

- 추론의 mixed precision은 `run.eval_amp`만 따른다. 학습용 `run.amp`는 무시하므로, 학습에 쓴 YAML을 그대로 `--config`로 넘겨도 된다.

추론을 진행하면 추론에 소요되는 시간을 측정하며, 추론이 끝나면 소요 시간이 출력된다.
- 예시
  ```
  Latency per image: p50 182.4 ms, p95 241.0 ms | throughput 5.21 img/s | total 19.20 s for 100 images
  Predicted boxes: 1873
  ```

### 결과 JSON 형식

- PubLayNet의 annotation 구조에 기반함

```json
{
  "images": [
    {"id": 1, "file_name": "PMC1234567_00003.jpg", "width": 612, "height": 792}
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [72.5, 104.0, 457.75, 584.75],
      "area": 267667.31,
      "iscrowd": 0,
      "score": 0.97
    }
  ],
  "categories": [
    {"id": 1, "name": "Text"}, {"id": 2, "name": "Title"}, {"id": 3, "name": "List"},
    {"id": 4, "name": "Table"}, {"id": 5, "name": "Figure"}
  ]
}
```

- `images`: 입력 이미지. 예측 결과가 존재하지 않아도 포함함
  - `id`: 입력 이미지를 파일 이름순으로 정렬해 1부터 붙인 번호
  - `file_name`: 입력 파일명
  - `width`, `height`: 원본 이미지의 크기
- `annotations`: 예측 box 정보. annotations 하나는 곧 bbox 하나
  - `bbox`: 원본 이미지 좌표의 `[x, y, width, height]`
  - `area`: `width × height`
  - `iscrowd`: PubLayNet과 동일한 구색을 위해 명시됨. 사용되지 않아 값이 고정임
  - `score`: 예측 신뢰도
- `categories`: 추론된 클래스. PubLayNet category 명시를 그대로 따름

## MLflow
MLflow 기록은 기본으로 켜져 있다(`tracking.enabled: true`).  
학습을 실행할 때마다 MLflow run이 하나씩 만들어지며, DDP에서는 rank 0 process만 기록한다.

### 기록 내용

| 종류 | 내용 |
|---|---|
| tag | `detector`(`dino` / `cascade_rcnn`), `action`(`train`), `distributed`(DDP 여부, `true` / `false`) |
| parameter | YAML과 CLI를 병합한 최종 설정 전체, `runtime.world_size`(GPU 개수). 학습 run은 추가로 `runtime.global_batch_size`, `runtime.batch_size_per_gpu`, train/val annotation 파일의 SHA-256(같은 데이터셋으로 학습했는지 확인하는 용도) |
| artifact | `effective-config.yaml`: 최종 설정 전체. 재개 학습이 같은 run에 이어 기록할 때는 `resume-configs/resume-<N>/`에 그 재개 시점의 최종 설정(`effective-config.yaml`)과 runtime 값(`runtime.yaml`: GPU 개수, batch 크기, annotation SHA-256)을 추가로 저장한다(N은 재개 횟수). |
| metric | 아래 표 |

| metric | DINO | Cascade R-CNN |
|---|---|---|
| `train/*`: step마다의 loss와 LR | x축 = 학습 step, `tracking.log_every_steps` 간격으로 기록 | 같음 |
| `train_epoch/*`: epoch 평균 loss, 학습 처리량, peak GPU memory | x축 = epoch | 없음 |
| `runtime/*`: epoch 구간의 학습 처리량, peak GPU memory | 없음 (`train_epoch/*`에 포함) | x축 = 학습 step |
| `eval/*`: 평가 결과(COCO bbox mAP, category별 AP) | x축 = **epoch** | x축 = **학습 step** |

- DINO의 loss는 두 가지 이름으로 기록한다. `loss_bbox`처럼 이름만 있는 값은 loss weight를
  곱하기 전의 값이고, `loss_bbox_scaled`처럼 `_scaled`가 붙은 값은 loss weight를 곱한 값이다.
  `loss`는 `_scaled` 값의 합으로, 실제로 최적화하는 값이다.
- DINO에서 `dino.use_ema: true`이면 EMA 모델의 평가 결과를 `eval_ema/*`에 따로 기록한다.
- Cascade R-CNN의 `eval/*`는 평가가 실행된 step에 기록한다. 그 step이 `tracking.log_every_steps`
  간격과 맞지 않아도 빠뜨리지 않는다.
- 두 detector의 `eval/*` 곡선을 비교할 때는 x축 단위가 다르다는 점(DINO는 epoch, Cascade R-CNN은
  학습 step)에 주의한다.

### 재개 학습과 MLflow run

학습 run의 ID는 `paths.weights_dir/mlflow-run-id.txt`에 저장된다. `--resume` 또는
`--resume-step`으로 재개하면 이 ID의 이전 run 상태를 보고 기록할 run을 정한다.

| 이전 run 상태 | 동작 |
|---|---|
| 정상 종료(`FINISHED`)이고, 같은 experiment의 같은 detector 학습 run | 이전 run에 이어서 기록한다. 예: 12 epoch 학습을 마친 뒤 `training.epochs`를 늘려 이어서 학습하는 경우 |
| 오류로 중단(`FAILED`), 강제 종료(`KILLED`), 종료 처리 없이 끊김(`RUNNING`으로 남음), tracking 저장소에서 찾을 수 없음, 또는 experiment·detector가 다름 | 새 run을 만든다. 새 run의 `resume_of` tag에 이전 run ID를, `resume_source_status` tag에 이전 run 상태를 기록한다. |

중단된 run에 이어 기록하지 않는 이유: 중단된 run에는 마지막 checkpoint 이후 step의 metric까지
기록되어 있다. 재개 학습은 checkpoint 시점부터 다시 학습하므로, 같은 run에 이어 쓰면 같은
step에 값이 두 번 기록된다.

### 저장 위치와 설정

기본 저장 위치는 `sqlite:///mlflow.db`다. 학습을 실행한 디렉터리 기준의 상대 경로다.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

다른 MLflow tracking server를 쓰려면 `tracking.tracking_uri`를 지정한다. MLflow 기록을 끄려면
다음과 같이 실행한다.

```bash
python train.py \
  --config configs/dino_train.yaml \
  --options tracking.enabled=false
```

## 주요 구조

```text
dino_dit/
├── train.py                          # 학습 진입점 (단일 GPU / DDP)
├── inference.py                      # 추론 진입점 (이미지 파일 / 디렉터리)
├── configs/                          # 실험 설정 YAML: detector별 로컬용(*_train.yaml), Colab용(*_colab.yaml)
├── scripts/
│   ├── build_dino_ops.sh             # DINO deformable attention CUDA extension 빌드
│   └── download_from_huggingface.py  # PubLayNet 다운로드 및 COCO 형식 변환
├── src/dit_layout_bench/
│   ├── arguments.py                  # CLI 인자 해석, YAML과 CLI 값을 병합해 RunConfig 생성
│   ├── config.py                     # YAML 병합 규칙과 RunConfig
│   ├── settings_validation.py        # 설정 값 범위 검사
│   ├── paths.py                      # 고정 파일 이름 (recent.pth, recent-step.pth, mlflow-run-id.txt)
│   ├── launcher.py                   # --devices 해석과 GPU별 process 생성
│   ├── runtime.py                    # CUDA 장치 선택과 DDP process group 생성·해제
│   ├── backends/                     # detector별 연결 코드 (dino.py, cascade_rcnn.py)
│   ├── models/                       # DiT backbone(dit.py)과 두 detector가 공유하는 pyramid(pyramid.py)
│   ├── resources/                    # detector별 기본 YAML, DINO 원본 형식의 연결 설정
│   ├── data.py, spec.py              # PubLayNet 데이터 로딩과 category 정의
│   ├── optim.py                      # backbone과 detector의 LR을 나눈 parameter group
│   ├── evaluation.py                 # category별 AP 출력
│   ├── checkpoint.py                 # checkpoint 읽기와 shape 검사
│   ├── prediction.py                 # prediction JSON과 visualization 이미지 생성
│   ├── tracking.py                   # MLflow 기록
│   └── _vendor/dino/                 # IDEA-Research DINO 원본 소스 (Apache-2.0 LICENSE 포함)
```

이 저장소는 외부 DiT·DINO 저장소 없이 단독으로 실행된다.

- **DINO**: IDEA-Research DINO 원본 소스를 `src/dit_layout_bench/_vendor/dino/`에 포함했다.
  원본 Apache-2.0 LICENSE를 함께 보존한다. 학습 루프와 checkpoint 저장·재개 등 이 프로젝트에
  필요한 부분은 수정했다.
- **DiT backbone과 pyramid**: 원본 DiT detection 코드(`unilm/dit`의 `ditod`)에는 MPViT에서
  유래한 코드가 포함되어 있다. 라이선스 문제를 피하기 위해 이 코드를 가져오거나 import하지 않고,
  공개된 DiT/BEiT 구조를 표준 PyTorch 연산으로 다시 구현했다. 문서 상단의 "clean-room DiT"가
  이 구현을 가리킨다. weight 이름과 shape는 원본과 같으므로 DiT pretrained checkpoint를 그대로
  불러올 수 있다.

관련 문서:

| 문서 | 내용 |
|---|---|
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 외부 구성 요소와 라이선스 |
| [TODO.md](TODO.md) | 남은 비교 실험 |
