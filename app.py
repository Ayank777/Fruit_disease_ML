import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import os

# --- Device ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Dataset Path & Model Path ---
dataset_dir = r"./archive (1)"
model_path = r"./fruit_disease_model.pth"

# --- Transforms ---
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

# --- Label Loader (Lite) ---
class FruitDiseaseDatasetLite:
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.fruit_to_idx = {}
        self.disease_to_idx = {}
        fruit_idx = 0
        disease_idx = 0

        for fruit_name in os.listdir(root_dir):
            fruit_path = os.path.join(root_dir, fruit_name)
            if not os.path.isdir(fruit_path):
                continue
            if fruit_name not in self.fruit_to_idx:
                self.fruit_to_idx[fruit_name] = fruit_idx
                fruit_idx += 1

            for disease_name in os.listdir(fruit_path):
                disease_path = os.path.join(fruit_path, disease_name)
                if not os.path.isdir(disease_path):
                    continue
                if disease_name not in self.disease_to_idx:
                    self.disease_to_idx[disease_name] = disease_idx
                    disease_idx += 1

# --- Model ---
class MultiOutputCNN(nn.Module):
    def __init__(self, num_fruits, num_diseases):
        super(MultiOutputCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)
        self.fc_shared = nn.Linear(256 * 8 * 8, 512)
        self.fc_fruit = nn.Linear(512, num_fruits)
        self.fc_disease = nn.Linear(512, num_diseases)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.pool(F.relu(self.conv4(x)))
        x = x.view(-1, 256 * 8 * 8)
        x = self.dropout(F.relu(self.fc_shared(x)))
        fruit_out = self.fc_fruit(x)
        disease_out = self.fc_disease(x)
        return fruit_out, disease_out

# --- Initialize dataset info (labels) ---
dataset_info = FruitDiseaseDatasetLite(dataset_dir)
num_fruits = len(dataset_info.fruit_to_idx)
num_diseases = len(dataset_info.disease_to_idx)

# --- Load Model ---
model = MultiOutputCNN(num_fruits, num_diseases).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# --- Streamlit UI ---
st.title("🍏 Fruit Disease Detection")

uploaded_file = st.file_uploader("Upload a fruit image...", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_column_width=True)
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out_fruit, out_disease = model(img_tensor)
        fruit_idx = torch.argmax(out_fruit, 1).item()
        disease_idx = torch.argmax(out_disease, 1).item()

    fruit_class = [k for k, v in dataset_info.fruit_to_idx.items() if v == fruit_idx][0]
    disease_class = [k for k, v in dataset_info.disease_to_idx.items() if v == disease_idx][0]
    st.success(f"Predicted Fruit: {fruit_class}")
    st.warning(f"Predicted Disease: {disease_class}")
