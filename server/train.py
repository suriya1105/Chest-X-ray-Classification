import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torch.utils.data import DataLoader
import time
import copy
from tqdm import tqdm

# Import our custom dataset & transforms
# Assuming this script is run from DacNet/ root
from server.utils.dataset import ChestXRayDataset, get_transforms, CLASSES

def train_model(data_dir, output_dir, num_epochs=10, batch_size=16, learning_rate=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Prepare Data
    print("Preparing Data Loaders...")
    train_dataset = ChestXRayDataset(root_dir=data_dir, transform=get_transforms(is_training=True))
    
    # Simple split if no val folder, otherwise use val folder
    # For now, assuming data_dir has strict 4 folders, we'll just train on all for simplicity 
    # or split if len > 0
    if len(train_dataset) == 0:
        print(f"CRITICAL: No images found in {data_dir}. Please populate with subfolders: {CLASSES}")
        return

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0) # 0 workers for Windows safety
    
    print(f"Found {len(train_dataset)} training images.")

    # 2. Setup Model (DenseNet121 as per original paper/project spirit, but adapted for 4 classes)
    print("Setting up Model...")
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    
    # Replace classifier
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, len(CLASSES))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # 3. Training Loop
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 10)

        model.train()
        running_loss = 0.0
        running_corrects = 0

        # Progress bar
        pbar = tqdm(train_loader, desc='Training')
        
        for inputs, labels in pbar:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
            pbar.set_postfix({'loss': loss.item()})

        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)

        print(f"Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

        # Save Checkpoint
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_path = os.path.join(output_dir, 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"Saved new best model to {save_path}")

    print("Training complete.")

if __name__ == '__main__':
    # Configuration
    DATA_DIR = os.path.join(os.getcwd(), 'data', 'Labeled') # Must contain subfolders: Normal, Pneumonia, COVID-19, Tuberculosis
    OUTPUT_DIR = os.path.join(os.getcwd(), 'models')
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Mock data check (optional auto-generation could go here, but keeping it strict for now)
    train_model(DATA_DIR, OUTPUT_DIR)
