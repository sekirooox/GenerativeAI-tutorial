from dataclasses import dataclass
@dataclass
class Config:
    # 训练参数
    
    # 模型配置
    ch:int = 64
    kernel_size: int = 4
    stride:int = 2
    padding:int = 1
    latent_dim:int = 256
    # 图像配置
    data_root:str = "/home/a2023102747/.cache/kagglehub/datasets/jessicali9530/celeba-dataset/versions/2/img_align_celeba/img_align_celeba"
    img_size = 64