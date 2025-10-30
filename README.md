# Fruit_disease_ML
# Fruit Disease Detection Web App

This project is a Streamlit web application for detecting fruit diseases using a deep learning model built with PyTorch.

## Features

- Upload an image of a fruit.
- Detect the fruit type and disease using a multi-output convolutional neural network.
- Display the predicted fruit and disease on the app interface.

## Project Structure

- `app.py` - Main Streamlit app script.
- `fruit_disease_model.pth` - Pretrained PyTorch model weights.
- `dataset_dir/` - Dataset folder used to map fruit and disease labels.
- Other necessary files such as this README and dependencies description.

## Installation

1. Clone the repository:
git clone <repository-url>
cd <repository-folder>

2. Create a Python virtual environment (optional but recommended):
python -m venv venv
source venv/bin/activate # Linux/macOS
venv\Scripts\activate # Windows

3. Install dependencies:
pip install requirements.txt

4. .pth and archive(1)
The above two files are of trained model and data set and it has to be included in the folder which is pulled from the github .
It is given in the Zip file provided while submition
## Usage

To run the Streamlit app locally:

streamlit run app.py

Open the displayed local URL in your browser to access the app.

## How it works

- The app loads a pretrained CNN model that predicts fruit and disease classes simultaneously.
- Upload the image from given dataset (archive(1))
- Uploaded images are transformed and passed through the model.
- Predictions are mapped back to human-readable labels using the dataset directory structure.
- Results are shown on the app interface in real-time.