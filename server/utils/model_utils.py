# utils/model_utils.py
import torch
import torch.nn as nn
from torchvision.models import densenet121, DenseNet121_Weights
import cv2
import numpy as np
from huggingface_hub import hf_hub_download

# Disease labels
# Disease labels
# UPDATED: 4 Classes
DISEASE_LIST = ['Normal', 'Pneumonia', 'COVID-19', 'Tuberculosis']

# Load trained CheXNet model
class CheXNet(nn.Module):
    def __init__(self, num_classes=14):
        super().__init__()
        base_model = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1)
        self.features = base_model.features
        self.classifier = nn.Linear(base_model.classifier.in_features, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)

def load_model(device):
    # Try loading local best_model.pth first
    import os
    from torchvision import models
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) # server/utils -> server -> DacNet
    model_path = os.path.join(base_dir, 'models', 'best_model.pth')
    
    if os.path.exists(model_path):
        print(f"Loading local trained model from {model_path}")
        model = models.densenet121()
        num_features = model.classifier.in_features
        model.classifier = nn.Linear(num_features, len(DISEASE_LIST))
        
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        return model
    else:
        print("Local model not found. Using untrained skeleton for UI demo.")
        # Alternatively, we could download the old one, but it has 14 classes which breaks our new UI logic.
        # So we return an initialized 4-class model with random weights so the app doesn't crash on 'predict'.
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        num_features = model.classifier.in_features
        model.classifier = nn.Linear(num_features, len(DISEASE_LIST))
        model.to(device)
        model.eval()
        return model

def predict(model, img_tensor, device):
    with torch.no_grad():
        output = model(img_tensor.unsqueeze(0).to(device))
        probs = torch.sigmoid(output[0]).cpu().numpy()
    
    # Sort all results by descending probability
    # Sort all results by descending probability
    sorted_probs = sorted(zip(DISEASE_LIST, probs), key=lambda x: x[1], reverse=True)
    # Convert numpy floats to python floats for JSON serialization
    return {k: float(v) for k, v in sorted_probs}

def generate_gradcam(model, input_tensor, target_class, device):
    features = []
    gradients = []

    def forward_hook(module, input, output):
        features.append(output.detach())

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach())

    last_conv_layer = model.features[-1]
    forward_handle = last_conv_layer.register_forward_hook(forward_hook)
    backward_handle = last_conv_layer.register_backward_hook(backward_hook)

    model.zero_grad()
    output = model(input_tensor.unsqueeze(0).to(device))
    class_score = output[0][target_class]
    class_score.backward()

    grads = gradients[0]
    fmap = features[0]

    weights = grads.mean(dim=[2, 3], keepdim=True)
    cam = (weights * fmap).sum(dim=1).squeeze()
    cam = torch.relu(cam).cpu().numpy()

    cam = cam - cam.min()
    cam = cam / cam.max() if cam.max() != 0 else cam
    cam = cv2.resize(cam, (224, 224))

    forward_handle.remove()
    backward_handle.remove()

    return cam
