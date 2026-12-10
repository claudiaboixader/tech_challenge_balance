# Balance OS — Face Gate Prototype

This project is a prototype for a lightweight on-device pre-filter ("gate") designed to sit in front of Balance OS's explicit-content classifier, skipping frames that likely contain no human face to save CPU and battery. It includes a custom-trained ShuffleNet-based model and an off-the-shelf baseline for comparison.


## Project Structure

```text
tech_challenge_balance/
├── README.md
├── PRODUCT_MEMO.md
├── README_instructions.md
├── requirements.txt
├── main.py
├── eval_app.py
├── models/
│   ├── *.onnx
│   └── *.pt
├── data/
│   ├── screenshots/
│   │   ├── negative/
│   │   └── positive/
│   ├── negatives/
│   │   ├── train/
│   │   └── val/
│   └── widerface/
├── output/
│   ├── evaluations/
│   │   ├── baseline/
│   │   └── custom/
│   └── predictions/
└── src/
    ├── utils.py
    ├── data.py
    ├── train.py
    ├── evaluate.py
    └── model.py
```

## How the Code Works

The project is divided into small modules so that data preparation, model definition,
training, inference, and evaluation do not depend on each other unnecessarily.

It has three principal workflows: 
1. **Training** a custom model from public datasets. This can be done from command line with `main.py train --model custom`.
2. **Evaluating** either the custom model or an off-the-shelf baseline. This can be done from command line with `main.py eval --model custom` or by deploying the `eval_app.py` GUI, which allows you to play interactively with the image samples, different models trained, and thresholds. You can do so by executing `streamlit run eval_app.py` from the command line.
3. **Predicting** on individual images using the selected model. This can be done from command line with `main.py predict --model custom`.


## Setup

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate       # macOS/Linux
# .venv\Scripts\activate        # Windows PowerShell

pip install --upgrade pip
pip install -r requirements.txt
```

## Main Commands

All workflows run through `main.py` and support both `--model custom` and `--model baseline`
on the same evaluation interface.

```bash
# Train or prepare a model
python main.py train --model custom --epochs 20 --output models/custom_pw_4_5.onnx --pos-weight 4.5   
python main.py train --model baseline --output models/baseline.onnx

# Evaluate custom and baseline detectors
python main.py eval --model custom --model-name custom_pw_4_5 --pos-dir data/screenshots/positive --negatives-dir data/screenshots/negative --threshold 0.4
python main.py eval --model baseline --pos-dir data/screenshots/positive --negatives-dir data/screenshots/negative --threshold 0.4

# Run single-image prediction and compute model's detection latency
python main.py predict --model custom --image custom_data/screenshots/example.jpeg --threshold 0.5
python main.py predict --model baseline --image custom_data/screenshots/example.jpeg --threshold 0.5
```

## Training Parameters

* `--model` selects which model to train. It can be either `custom` or `baseline`.
* `--epochs` specifies the number of training epochs.
* `--pos-weight` sets the weight for positive samples during training.
* `--output` defines the path where the trained model will be saved.

## Evaluation parameters

* `--threshold` controls whether a detected face is considered a gate PASS. A lower
  threshold keeps more images for the heavy classifier and prioritizes recall. A higher threshold filters more images and prioritizes precision. The default is `0.5`.
* `--model` selects which model to use. It can be either `custom` or `baseline`.
* `--model-name` is used to name the output model. It is optional, but recommended.
* `--max-samples` limits the number of positive and negative images. Use `0` for all
  available images.
* `--vis-count` sets the number of positive and negative annotated images written under
  `output/evaluations/<model>/`.
* `--pos-dir` can replace the default WIDER FACE positive records with images from a
  custom folder. No separate annotations are required in that mode.
* `--negatives-dir` selects the folder used as the negative evaluation set.

## Data Used

* **WIDER FACE:** Public face detection benchmark [dataset](http://shuoyang1213.me/WIDERFACE/). It contains positive face samples for training and validation, so a separate negative dataset was also created. The intended split used up to 1,200 training samples and up to 200 validation samples per class in the training pipeline.
* **COCO 2017:** Public [dataset](https://cocodataset.org/#download). It was used to create negative samples for the custom model. Images containing people were filtered out, and the remaining images were used as non-face examples.
* **Screenshot Evaluation Set:** Captured from a personal phone. It is used for evaluation only. More detaila bout how it was generated can be found in the `PRODUCT_MEMO.md` file.
