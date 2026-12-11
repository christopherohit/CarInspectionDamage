# CarInspectionDamage

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![YOLO](https://img.shields.io/badge/YOLO-Object%20Detection-00FFFF?style=flat-square)
![Detectron2](https://img.shields.io/badge/Detectron2-Instance%20Segmentation-539BF5?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-REST%20API-22272E?style=flat-square&logo=flask&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)

An end-to-end computer vision pipeline for automated vehicle damage inspection, part detection, instance segmentation, and repair cost estimation. Built with YOLO (`RestructYolo/`) and Detectron2 (`RestructModelings/`), and exposed through a Flask-RESTful API (`run_api.py`), a CLI runner (`program.py`), and a real-time image/video visualizer (`DemoVideo.py`).

![Vehicle Damage Detection](assets/teaser-car-damage.jpg)

---

## Awards & Publications

- **Top 10 Products in AI Award 2022**: Automated car-damage estimation system achieving `97.69%` accuracy with automated damage-area localization and repair-cost estimation.
- **Journal of Information and Telecommunication (Jun 2024)**: *"Powering AI-driven car damage identification based on the VeHIDE dataset"* · [DOI: 10.1080/24751839.2024.2367387](https://doi.org/10.1080/24751839.2024.2367387)
- **IEEE KSE (Sep 2023)**: *"VehiDE Dataset: New dataset for Automatic vehicle damage detection in Car insurance"* (13,945 images, 32,000+ annotations across 8 damage categories) · [DOI: 10.1109/KSE59128.2023.10299490](https://doi.org/10.1109/KSE59128.2023.10299490)

```bibtex
@article{huynh2024powering,
  title={Powering AI-driven car damage identification based on the VeHIDE dataset},
  author={Huynh, Nhan and others},
  journal={Journal of Information and Telecommunication},
  year={2024},
  month={jun},
  publisher={Taylor & Francis},
  doi={10.1080/24751839.2024.2367387}
}

@inproceedings{huynh2023vehide,
  title={VehiDE Dataset: New dataset for Automatic vehicle damage detection in Car insurance},
  author={Huynh, Nhan and others},
  booktitle={2023 15th International Conference on Knowledge and Systems Engineering (KSE)},
  year={2023},
  month={sep},
  organization={IEEE},
  doi={10.1109/KSE59128.2023.10299490}
}
```

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Vehicle Image / Video"] --> B["Vehicle Detection & Blur Check<br/>(trainCarObject.py, mainBlurDetect.py)"]
    B --> C["Car Part, Corner & Make/Model<br/>(RestructYolo/, mainCodeCarPart.py)"]
    B --> D["Damage Instance Segmentation<br/>(RestructModelings/, Mask R-CNN)"]
    C --> E["Damage Mapping & Cost Estimation<br/>(mainCodePriceEstimated.py)"]
    D --> E
    E --> F["Outputs<br/>(Flask API / CLI / DemoVideo.py)"]
```

---

## Repository Structure

```text
CarInspectionDamage/
├── src/                        # Core inspection modules & Flask-RESTful handlers
│   ├── trainCarObject.py       # Vehicle bounding-box & area detection (YOLO)
│   ├── mainBlurDetect.py       # Image blur detection
│   ├── mainCodeCarPart.py      # Car part detection across 18 vehicle classes
│   ├── mainCodeCorner.py       # Vehicle viewpoint / corner classification
│   ├── mainCodeMakeModel.py    # Vehicle make & model classification
│   ├── mainCodeSegmentationInstances.py # Damage instance segmentation
│   ├── mainSegmentationsV3.py  # V3 segmentation inference logic
│   ├── mainCodePriceEstimated.py        # Automated damage repair cost estimation
│   └── utilsV3/                # Model loading, request parsing & output formatting
├── RestructYolo/               # YOLO training, detection, validation & export pipeline
├── RestructModelings/          # Detectron2 modeling, configs, engine & visualization
├── YamlFile/                   # Mask R-CNN model configuration files
├── version3function/           # V3 processing pipeline (process.py)
├── via2coco/                   # VIA-to-COCO dataset annotation conversion utilities
├── utils/                      # Dataset registration & image helpers
├── run_api.py                  # Flask-RESTful API server
├── program.py                  # CLI inference script (Base64 image input)
├── DemoVideo.py                # Image/video prediction visualization demo
├── predictor.py                # VisualizationDemo & AsyncPredictor wrapper
├── Dockerfile                  # Container image definition
├── docker-compose.yml          # Multi-container orchestration
├── requirements.txt            # CPU/core Python dependencies
└── requirements-gpu.txt        # GPU Python dependencies
```

---

## API Endpoints (`run_api.py`)

| Endpoint | Handler | Purpose |
| :--- | :--- | :--- |
| `/DetectCar` | `Calculate_AreaDetect` | Detect vehicle region and bounding-box area |
| `/CheckBlur` | `CheckBlur` | Validate whether the input vehicle image is blurry |
| `/ClassCorner` | `ClassCorner` | Classify vehicle viewpoint / corner angle |
| `/CarPartDetect` | `CarPartDetect` | Detect vehicle parts (bumpers, doors, lights, wheels, etc.) |
| `/Make_Model` | `Make_Model` | Identify vehicle make and model |
| `/InstanceSegmentations` | `Physical_Segmentations` | Segment physical vehicle damage instances |
| `/AIEstimate` | `AIPredictCost` | Estimate repair cost from detected part damage |
| `/VersionNew` | `VersionIsNew` | V3 combined inspection endpoint |

---

## Installation & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
# Or for GPU environments:
pip install -r requirements-gpu.txt
```

### 2. Run the Flask API Server

```bash
python run_api.py
```

### 3. Run CLI or Video Demo

```bash
# CLI inspection (accepts Base64-encoded image input)
python program.py

# Image / video visualization demo
python DemoVideo.py --help
```

### 4. Docker Deployment

```bash
docker-compose up --build
```
