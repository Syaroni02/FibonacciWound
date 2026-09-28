
<img width="1920" height="1080" alt="1" src="https://github.com/user-attachments/assets/0cda109a-22a5-45c7-bb53-07c8f24c4079" />

# FiboWound-UNet: An Ultra-Lightweight Fibonacci-Guided Network for Boundary-Aware Wound Segmentation and Remote Monitoring
This repository contains the official implementation of the paper:
"FiboWound-UNet: An Ultra-Lightweight Fibonacci-Guided Network for Boundary-Aware Wound Segmentation and Remote Monitoring"

The main contributions of this study are as follows:
1.	We propose a lightweight Fibonacci-guided U-Net architecture for medical wound segmentation.
2.	We introduce a Fibonacci multi-scale convolution block using depthwise separable convolutions and Fibonacci-spaced dilation rates.
3.	We design a golden-ratio skip fusion mechanism to combine local encoder features with coarser contextual information.
4.	We propose a Fibonacci boundary-aware loss function to improve contour consistency for irregular wound boundaries.
5.	We develop a Telegram-based remote monitoring prototype to demonstrate the practical deployment of the proposed model.
-------------------------------------------------------------------------------
## Project Structure
```text
FiboWound-UNet/
│
├── Image/                          # Manuscript raw images 
├── Telegram/                       # Ablation modules test and results for Telegram monitoring 
│   ├── Attention/                  # No Attention module test
│   ├── Dilation/                   # No Dilation module test
│   ├── Full/                       # Full module test
│   └── No_Golden_Skip/             # No Golden skip module test
│
├── Training_Model_Dataset_1/       # Training model results on Dataset 1
├── Training_Model_Dataset_2/       # Training model results on Dataset 2
│
├── Category.xlsx                   # Category testing results following total wound category
├── Telegram_Wound_Ablation.py      # Telegram running server code
├── WoundFiboCategory.ipynb         # Jupyter file for FiboWound-UNet category testing
├── Wound_Comparative_Model.py      # Source code of all previous comparative models
├── Wound_fibonacci_Dataset1.ipynb  # Training model Jupyter notebook for Dataset 1
├── Wound_fibonacci_Dataset2.ipynb  # Training model Jupyter notebook for Dataset 2
└── README.md                       # Repository documentation

-------------------------------------------------------------------------------
## Installation

1. Create environment (for Windows):  
conda create -n fibowound python=3.9  
conda activate fibowound

2. Install dependencies:  
pip install -r requirements.txt
-------------------------------------------------------------------------------

## Dataset Preparation

Datasets are not included in this repository.

Please download and place them under:

Datasets/  
│── Combine Wound Dataset (CWD-2760)/  
│── FuSeg Challenge 2021/  

-------------------------------------------------------------------------------

## Running FiboWound-UNet (Training & Testing)

Run the FiboWound-UNet pipeline:

Wound_fibonacci_Dataset1 or 2.ipynb

This will:
1. Construct the Liquid State Machine
2. Load dataset
3. Train and evaluate the model
4. Save outputs under Results/

-------------------------------------------------------------------------------

## Results

All experiment outputs will be saved into the Results/ directory.  
Git ignores this directory.

-------------------------------------------------------------------------------
