import os
import zipfile
import requests
from pathlib import Path
import shutil

import torch
import torchvision
from torchvision import transforms
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"

try:
    from torchinfo import summary
except:
    print("[INFO] Couldn't find torchinfo... installing it.")
    !pip install -q torchinfo
    from torchinfo import summary

try:
    from going_modular.going_modular import data_setup, engine
except:
    print("[INFO] Couldn't find going_modular scripts... downloading them from GitHub.")
    !git clone https://github.com/mrdbourke/pytorch-deep-learning
    !mv pytorch-deep-learning/going_modular .
    !rm -rf pytorch-deep-learning
    from going_modular.going_modular import data_setup, engine

try:
    from helper_functions import plot_loss_curves
except:
    print("[INFO] Couldn't find helper_functions.py, downloading...")
    with open("helper_functions.py", "wb") as f:
        import requests
        request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py")
        f.write(request.content)
    from helper_functions import plot_loss_curves

try:
    from sklearn.model_selection import train_test_split
except:
    print("[INFO] Couldn't find scikit-learn... installing it.")
    !pip install -q scikit-learn
    from sklearn.model_selection import train_test_split

try:
    import kagglehub
except:
    print("[INFO] Couldn't find kagglehub... installing it.")
    !pip install -q kagglehub
    import kagglehub


# 1. Download and prepare the TrashNet dataset

local_data_path = Path("data/")
local_raw_trashnet_path = local_data_path / "trashnet_raw"
local_split_trashnet_path = local_data_path / "trashnet_split"

train_dir = local_split_trashnet_path / "train"
test_dir = local_split_trashnet_path / "test"

if train_dir.is_dir() and len(list(train_dir.iterdir())) > 0 and test_dir.is_dir() and len(list(test_dir.iterdir())) > 0:
    print(f"TrashNet dataset already exists and is split at {local_split_trashnet_path}.")
else:
    print(f"Did not find prepared TrashNet dataset in local split directory, setting up...")
    local_data_path.mkdir(parents=True, exist_ok=True)

    if not local_raw_trashnet_path.is_dir() or not any(local_raw_trashnet_path.iterdir()):
        print("Downloading TrashNet dataset from KaggleHub...")

        kagglehub_download_base_path = kagglehub.dataset_download("feyzazkefe/trashnet")
        print(f"Dataset downloaded to: {kagglehub_download_base_path}")

        trashnet_source_path = Path(kagglehub_download_base_path) / "dataset-resized"

        if not trashnet_source_path.is_dir():
            if any((Path(kagglehub_download_base_path) / cls).is_dir() for cls in ["cardboard", "glass", "metal", "paper", "plastic", "trash"]):
                trashnet_source_path = Path(kagglehub_download_base_path)
                print(f"Assuming {kagglehub_download_base_path} is the root of the class folders.")
            else:
                raise FileNotFoundError(f"Could not find TrashNet image folders within {kaggle_download_base_path}. Expected 'dataset-resized' or class folders directly.")
        else:
            print(f"Found TrashNet images in subdirectory: {trashnet_source_path}")

        print(f"Copying TrashNet data from KaggleHub cache ({trashnet_source_path}) to {local_raw_trashnet_path}...")
        if trashnet_source_path.is_dir():
            shutil.copytree(trashnet_source_path, local_raw_trashnet_path, dirs_exist_ok=True)
            print("Copy complete.")
        else:
            raise FileNotFoundError(f"TrashNet source path '{trashnet_source_path}' does not exist or is not a directory after KaggleHub download.")
    else:
        print(f"TrashNet raw data already exists locally at {local_raw_trashnet_path}.")

    if not (train_dir.is_dir() and len(list(train_dir.iterdir())) > 0):
        print("Splitting TrashNet dataset into train and test directories...")
        train_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

        class_folders_source = [d for d in local_raw_trashnet_path.iterdir() if d.is_dir()]

        if not class_folders_source:
            print(f"Error: No class subfolders found directly under {local_raw_trashnet_path}. This indicates an issue with dataset structure or copying.")
            raise FileNotFoundError(f"No class subfolders found directly under {local_raw_trashnet_path}.")
        else:
            for class_folder in class_folders_source:
                class_name = class_folder.name
                (train_dir / class_name).mkdir(parents=True, exist_ok=True)
                (test_dir / class_name).mkdir(parents=True, exist_ok=True)

                all_images = list(class_folder.glob("*.jpg"))
                if not all_images:
                    print(f"Warning: No images found in {class_folder}. Skipping split for this class.")
                    continue

                #train_images, test_images = train_test_split(all_images, test_size=0.2, random_state=42) # 80/20 split
                train_images, test_images = train_test_split(all_images, test_size=0.1, random_state=42) # 90/10 split

                for img_path in train_images:
                    shutil.copy(img_path, train_dir / class_name / img_path.name)
                for img_path in test_images:
                    shutil.copy(img_path, test_dir / class_name / img_path.name)
            print("TrashNet dataset split complete.")
    else:
        print("TrashNet dataset already split.")

trashnet_class_names = sorted([item.name for item in train_dir.iterdir() if item.is_dir()])
if not trashnet_class_names:
    print("Error: Could not determine TrashNet class names from train directory. This might indicate an issue with dataset structure or splitting.")
    raise ValueError("Could not determine TrashNet class names.")
else:
    print(f"TrashNet classes: {trashnet_class_names}")


# 2. Create DataLoaders

weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT
auto_transforms = weights.transforms()


train_dataloader_trashnet, test_dataloader_trashnet, class_names_trashnet = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=auto_transforms,
    batch_size=32
)

print(f"Train dataloader for TrashNet: {train_dataloader_trashnet}")
print(f"Test dataloader for TrashNet: {test_dataloader_trashnet}")
print(f"Class names for TrashNet: {class_names_trashnet}")


# 3. Get and set up the pretrained model (EfficientNet_B0)
model_trashnet = torchvision.models.efficientnet_b0(weights=weights).to(device)


output_shape_trashnet = len(class_names_trashnet)
torch.manual_seed(42)
torch.cuda.manual_seed(42)
model_trashnet.classifier = nn.Sequential(
    nn.Dropout(p=0.2, inplace=True),
    nn.Linear(in_features=1280,
              out_features=output_shape_trashnet,
              bias=True)
).to(device)

print("\n--- Model Summary for TrashNet CNN (EfficientNet_B0 with custom head) ---")
summary(model_trashnet,
        input_size=(32, 3, 224, 224), # Batch size, color channels, height, width
        verbose=0, # Set to 1 or 2 for more detail
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"]
)

# 4. Define loss function and optimizer
loss_fn_trashnet = nn.CrossEntropyLoss()
optimizer_trashnet = torch.optim.Adam(model_trashnet.parameters(), lr=0.001)

print("\n--- Training TrashNet model ---")
from timeit import default_timer as timer
start_time_trashnet = timer()

results_trashnet = engine.train(
    model=model_trashnet,
    train_dataloader=train_dataloader_trashnet,
    test_dataloader=test_dataloader_trashnet,
    optimizer=optimizer_trashnet,
    loss_fn=loss_fn_trashnet,
    epochs=13, # Train for n epochs
    device=device
)

end_time_trashnet = timer()
print(f"[INFO] Total training time for TrashNet model: {end_time_trashnet-start_time_trashnet:.3f} seconds")

# 6. Evaluate the model by plotting loss curves
print("\n--- Plotting loss curves for TrashNet model ---")
plot_loss_curves(results_trashnet)

print("\nTrashNet model training and evaluation complete!")


# 7. Model evaluation using Precision, Recall, F1-score, and Confusion Matrix

print("\n### 7. Model evaluation using Precision, Recall, F1-score, and Confusion Matrix")
print("Now let's evaluate our model in more detail using Precision, Recall, F1-score metrics and build a Confusion Matrix. This will help us understand the model's performance for each class individually.")

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

model_trashnet.eval()

all_preds = []
all_labels = []

print("Collecting model predictions for the test set...")
with torch.inference_mode():
    for inputs, labels in test_dataloader_trashnet:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model_trashnet(inputs)
        _, preds = torch.max(outputs, 1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

print("\n--- Classification Report ---")
print(classification_report(all_labels, all_preds, target_names=trashnet_class_names))

print("\n--- Confusion Matrix ---")
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=trashnet_class_names,
            yticklabels=trashnet_class_names)
plt.xlabel("Predicted class")
plt.ylabel("True class")
plt.title("Confusion Matrix for TrashNet")
plt.show()