import torch
from torchvision import transforms

def preprocess_image(image):
    """
    Preprocess the image for the model.
    1. Resize to 224x224
    2. Convert to Tensor
    3. Normalize using ImageNet mean and std
    """
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225]),
    ])
    
    img_tensor = preprocess(image)
    return img_tensor
