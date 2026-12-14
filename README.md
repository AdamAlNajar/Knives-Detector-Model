<div align="center">

# 🛃 A Model trained to detect Knives and guns, For use by customs officers

### AI-powered X-ray baggage triage for customs & airport security

**YOLOv8s · PyTorch · Streamlit · OPIXray**

Upload an X-ray scan of a bag and get back the knives and scissors in it, with boxes drawn around each one and a **CLEAR / MANUAL INSPECTION** verdict.

![mAP50](https://img.shields.io/badge/mAP%4050-89.3%25-brightgreen)
![Precision](https://img.shields.io/badge/precision-89.9%25-brightgreen)
![Recall](https://img.shields.io/badge/recall-85.4%25-green)
![Model](https://img.shields.io/badge/model-YOLOv8s-blue)
![Python](https://img.shields.io/badge/python-3.x-blue)
![UI](https://img.shields.io/badge/UI-Streamlit-ff4b4b)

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
| `build_dataset.py` | Merges OPIXray with PIDray guns (and optionally CLCXray) into a 6-class dataset for Colab. |
| `train.py` | Fine-tunes `models/best.pt` at 640 px and saves the best weights to `models/best_guns.pt`. Resumes if interrupted. |
| `train_colab.ipynb` | Runs the training and the old-vs-new comparison on a Colab GPU. |
| `app.py` | The Streamlit triage app. The model is cached with `@st.cache_resource`, so it loads once per session. |
| `models/best.pt` | The trained detector, ready to use (Git LFS, about 22 MB). |

---

## 🚀 Quick start

### 1. Clone 

The Weights and models are on the repository, however the training dataset was removed to keep the repository light. You may find the training datasets [**here**](https://github.com/OPIXray-author/OPIXray)

```bash
git lfs install
git clone https://github.com/AdamAlNajar/Knives-Detector-Model.git
cd Knives-Detector-Model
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

## 🔁 Fine-tune with guns (Colab)

This adds a sixth class, `Gun`, to the existing knife detector.

**1. Get the data** and extract it into:

| Folder | Dataset |
|---|---|
| `data/raw/opixray/{train,test}` | [OPIXray](https://github.com/OPIXray-author/OPIXray) |
| `data/raw/pidray/{images,annotations}` | [PIDray, 2021 release](https://github.com/bywang2018/security-dataset) ([Kaggle mirror](https://www.kaggle.com/datasets/banan41k/xray-contraband-detection)) |
| `data/raw/clcxray/CLCXray` (optional) | [CLCXray](https://github.com/GreysonPhoenix/CLCXray) ([Kaggle mirror in YOLO format](https://www.kaggle.com/datasets/alirzaei/clcxray-yolo)) |

**2. Build the merged dataset.** This writes `data/xray_guns.zip`.

```bash
python build_dataset.py
```

**3. Train.** Upload the zip to Google Drive, open `train_colab.ipynb` in [Colab](https://colab.research.google.com) and follow the steps in it. To train on your own GPU instead, run `python train.py`.

The new weights are saved separately as `best_guns.pt`. Compare them with the old model before replacing `models/best.pt`.

> PIDray scans containing a knife are left out, because PIDray does not say which type of knife it is.

> ⚠️ All three datasets are for academic use only. `data/` is git-ignored; please do not republish it.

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
