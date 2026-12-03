# Structure-Centric Event Representation for Event-Mask-Annotation-Free Instance Segmentation （AAAI 2027）

This repository contains the official implementation for our EMAF instance segmentation framework for event cameras. The framework leverages a Structure-Aware Representation and cross-modal distillation from RGB-based foundation models (e.g., SAM) without requiring annotated event data.

## 1. Environment Configuration

The code is tested with **Python 3.9.0** and **PyTorch 1.9.0**.

The list of required library functions is shown in `requirements.txt`. 

## 2. Dataset and Weights

Download the required datasets and pre-trained weights from the following link: [...]


## 3. Training

To train the zero-shot instance segmentation model with cross-modal distillation, run the following command. You can modify the configuration file to adjust hyperparameters.

```bash
python train.py
```

## 4. Testing

To evaluate the trained model on the test set, run the following command:

```bash
python predict_mask.py
```
