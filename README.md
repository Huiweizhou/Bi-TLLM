# Bi-TLLM: A Bidirectional Temporal Large Language Model for Biomedical Hypothesis Generation

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)

This repository contains the official implementation of the paper **"Bi-TLLM: A Bidirectional Temporal Large Language Model for Biomedical Hypothesis Generation"**. 


## ⚙️ Installation

Run the following commands to create the environment and install the required dependencies:

```bash
conda create --name bitllm python=3.10
conda activate bitllm
pip install -r requirements.txt
```

## 📂 Data Preparation

The datasets required for training and evaluation are hosted on Hugging Face. 

1. **Download the data:** You can access and download all three datasets from our Hugging Face repository [here](https://huggingface.co/datasets/luzerwiki/Bi-TLLM).
2. **Extract the data:** Once downloaded, unzip the contents and place them into the `data/` directory in the root of this project.
3. **Preprocess the data:** Run the preprocessing script to format the datasets for the model:

```bash
python data/DatasetPreprocessing.py
```

## 🚀 Training and Evaluation

We provide example configuration files in the `config/` directory. You can easily start training or evaluation by passing the corresponding JSON configuration file to the main script.

### Training
To train the Bi-TLLM model, run the following commands with your desired training configuration:

```bash
python Bi-TLLM.py config/TrainConfig1.json
python Bi-TLLM.py config/TrainConfig2.json
```

### Evaluation
To evaluate the trained model on the test set, use the evaluation configuration:

```bash
python Bi-TLLM.py config/EvalConfig.json
```
