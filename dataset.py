import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from config import Config
import glob
import os

class CustomDataset(Dataset):
    def __init__(self, config:Config):
        self.data_root = config.data_root
        self.transform = transforms.Compose(
            [
                transforms.Resize(config.img_size),
                transforms.CenterCrop(config.img_size),
                transforms.ToTensor(),
            ]
        )
        self.img_paths = sorted(glob.glob(os.path.join(self.data_root,'*.jpg')))

    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, index)->torch.FloatTensor:
        img_path = self.img_paths[index]
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        return img 


# if __name__=='__main__':
#     config = Config()
#     img_paths = sorted(glob.glob(os.path.join(config.data_root,'*.jpg')))
#     print(f"Found {len(img_paths)} images in {config.data_root}")
#     index = 0
#     img = Image.open(img_paths[index]).convert("RGB")
#     img.save('figures/test.jpg')

