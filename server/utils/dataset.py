import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

# Define the exact 4 categories
CLASSES = ['Normal', 'Pneumonia', 'COVID-19', 'Tuberculosis']
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

class ChestXRayDataset(Dataset):
    def __init__(self, root_dir, transform=None, mode='train'):
        """
        Args:
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied on a sample.
            mode (string): 'train' or 'val'. Determines which subfolder to look in if applicable.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        # Expecting structure: root_dir/Category/Image.jpg
        # e.g., data/Labeled/Normal/img1.jpg
        
        for category in CLASSES:
            cat_dir = os.path.join(root_dir, category)
            if not os.path.exists(cat_dir):
                print(f"Warning: Directory not found: {cat_dir}")
                continue
                
            for filename in os.listdir(cat_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(cat_dir, filename), CLASS_TO_IDX[category]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a dummy tensor or skip (simplified here)
            return torch.zeros((3, 224, 224)), label

        if self.transform:
            image = self.transform(image)

        return image, label

def get_transforms(is_training=True):
    if is_training:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
