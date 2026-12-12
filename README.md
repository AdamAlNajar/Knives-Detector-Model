<div align="center">

# 🛃 ML-CUSTOMS-MODEL

### AI-powered X-ray baggage triage for customs & airport security

**YOLOv8s · PyTorch · Streamlit · OPIXray**

Upload an X-ray scan of a bag and get back the knives and scissors in it, with boxes drawn around each one and a **CLEAR / MANUAL INSPECTION** verdict.

![mAP50](https://img.shields.io/badge/mAP%4050-89.3%25-brightgreen)
![Precision](https://img.shields.io/badge/precision-89.9%25-brightgreen)
![Recall](https://img.shields.io/badge/recall-85.4%25-green)
![Model](https://img.shields.io/badge/model-YOLOv8s-blue)
![Python](https://img.shields.io/badge/python-3.x-blue)
![UI](https://img.shields.io/badge/UI-Streamlit-ff4b4b)

<img src="runs/detect/customs_xray_v1-4/val_batch0_pred.jpg" width="85%" alt="Model predictions on held-out OPIXray scans">

<sub>Real predictions on validation scans the model never trained on.</sub>

</div>

---

## ✨ What it does

Security officers look at thousands of bag scans a day, and a blade turned sideways or hidden under a laptop is easy to miss. This project trains an object detector to find **5 classes of prohibited sharp items** in X-ray images and puts it behind a simple web app an officer could use:

| | |
|---|---|
| 🔍 **Detects** | Folding knives, straight knives, scissors, utility knives, multi-tool knives |
| 🖼️ **Shows** | The original scan and an annotated threat overlay side by side |
| 🚦 **Decides** | 🚨 `MANUAL INSPECTION REQUIRED` with an itemised table, or ✅ `CLEAR` |
| 🎚️ **Tunable** | A confidence slider (0.15 – 0.90) to trade false alarms against misses |

---

## 📊 Results

Trained for **30 epochs** on OPIXray (YOLOv8s, 640 px, batch 16, about **5.2 h** on a GTX 1050 Ti). The best checkpoint is from **epoch 29**:

| Metric | Score |
|---|---|
| Precision | **0.899** |
| Recall | **0.854** |
| mAP@50 | **0.893** |
| mAP@50-95 | **0.419** |

### Per-class detection rate (normalised confusion matrix)

| Class | Correctly detected | Main confusion |
|---|---|---|
| ✂️ Scissor | **99%** | — |
| 🔧 Multi-tool Knife | **98%** | — |
| 🗡️ Folding Knife | **97%** | — |
| 📦 Utility Knife | **93%** | — |
| 🔪 Straight Knife | **79%** | 12% labelled as Utility Knife, 6% missed |

<details>
<summary><b>📈 Training curves, PR curve & confusion matrix</b></summary>

<br>

<img src="runs/detect/customs_xray_v1-4/results.png" width="100%">

<img src="runs/detect/customs_xray_v1-4/BoxPR_curve.png" width="49%"> <img src="runs/detect/customs_xray_v1-4/confusion_matrix_normalized.png" width="49%">

<img src="runs/detect/customs_xray_v1-4/BoxF1_curve.png" width="49%"> <img src="runs/detect/customs_xray_v1-4/labels.jpg" width="49%">

</details>

**Reading the numbers honestly:**
- High mAP@50 with lower mAP@50-95 means the model finds the items reliably but its boxes are not always tight. That is usually fine for triage, because an officer only needs to know where to look.
- **Straight knives are the weak spot.** They are thin and often seen edge-on, so they look a lot like utility blades.
- Most false alarms on clutter are predicted as *Utility Knife*. For a security screen, a false alarm is the cheaper mistake to make.
- The metrics come from the OPIXray **test** split, which was used as the validation set during training. There is no separate held-out test set.

---

## 🏗️ How it works

```
 OPIXray dataset (XML/TXT boxes)
            │
            ▼
  convert_opixray.py  ──►  YOLO format (data/yolo/images|labels/{train,val})
            │
            ▼
        train.py      ──►  fine-tune COCO-pretrained YOLOv8s  ──►  models/best.pt
            │
            ▼
         app.py       ──►  Streamlit UI: upload → detect → overlay → triage verdict
```

| File | Role |
|---|---|
| `convert_opixray.py` | Reads OPIXray annotations (Pascal-VOC XML **or** TXT, matched by filename) and writes normalised YOLO labels. Images with no valid boxes are skipped. |
| `train.py` | Fine-tunes `yolov8s.pt` for 30 epochs at 640 px and copies the best weights to `models/best.pt`. |
| `app.py` | The Streamlit triage app. The model is cached with `@st.cache_resource`, so it loads once per session. |
| `models/best.pt` | The trained detector, ready to use (Git LFS, about 22 MB). |

---

## 🚀 Quick start

### 1. Clone (with Git LFS)

The weights and dataset are stored in **Git LFS** and marked `export-ignore`, so GitHub's *Download ZIP* button **won't include them**. Clone the repo instead:

```bash
git lfs install
git clone https://github.com/AdamAlNajar/ML-CUSTOMS-MODEL.git
cd ML-CUSTOMS-MODEL
```

### 2. Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> `requirements.txt` installs PyTorch built for **CUDA 12.6**, the newest build that still supports Pascal GPUs such as the GTX 1050 Ti. On a newer GPU, or with no GPU, change the `--extra-index-url` / torch lines to match your setup (see [pytorch.org](https://pytorch.org/get-started/locally/)).

### 3. Run the scanner 🛃

```bash
streamlit run app.py
```

Open `http://localhost:8501`, upload a `.jpg` / `.png` X-ray scan and you get a verdict.

---

## 🔁 Retrain from scratch

**1. Rebuild the dataset from its parts**

```bash
# Linux / macOS
cat data.zip.part-* > data.zip && unzip data.zip

# Windows (cmd)
copy /b data.zip.part-00+data.zip.part-01+data.zip.part-02 data.zip
```

**2. (Optional) Convert the raw OPIXray annotations.** Skip this if `data/yolo/` already exists.

```bash
python convert_opixray.py
```

This expects `data/OPIXray/{train,test}` and writes `data/yolo/`.

**3. Check the dataset config.** `train.py` reads `data/xray.yaml`. If your copy doesn't have one, create it:

```yaml
path: data/yolo
train: images/train
val: images/val
names:
  0: Folding_Knife
  1: Straight_Knife
  2: Scissor
  3: Utility_Knife
  4: Multi-tool_Knife
```

**4. Train**

```bash
python train.py
```

> ⚠️ Ultralytics auto-numbers runs (`customs_xray_v1`, `-2`, `-3`, …). `train.py` copies weights from the un-numbered `customs_xray_v1` folder, so on a re-run you may need to copy `runs/detect/<latest run>/weights/best.pt` to `models/best.pt` yourself.

---

## 🗂️ Dataset

[**OPIXray**](https://github.com/OPIXray-author/OPIXray) (Wei et al., *ACM Multimedia 2020*) is a set of airport X-ray scans of baggage containing cutters, annotated by professional security inspectors. Many items are deliberately **occluded** by laptops, cables and clothing, which makes it a realistic benchmark.

Classes: `Folding_Knife` · `Straight_Knife` · `Scissor` · `Utility_Knife` · `Multi-tool_Knife`

Please check the OPIXray authors' terms before using the data or model outside research and education.

---

## 🛣️ Roadmap

- [ ] Grade risk by class and confidence instead of flagging everything as `HIGH`
- [ ] Improve straight-knife recall (more data, oversampling, larger `imgsz`)
- [ ] Add firearms, liquids, batteries and power banks (e.g. using SIXray / PIDray)
- [ ] Batch / folder scanning with a CSV inspection report
- [ ] Export to ONNX / TensorRT for real-time use on scanner hardware
- [ ] Hold out a proper test split separate from validation

---

## ⚠️ Disclaimer

This is an **educational / research prototype**. It is not a certified security screening system and must not replace trained human inspectors. It is designed to **assist** with triage, not to make the final decision.

---

<div align="center">

Built by **[Adam Al Najar](https://github.com/AdamAlNajar)** · Winter Break project ❄️

⭐ Star the repo if you found it useful!

</div>
