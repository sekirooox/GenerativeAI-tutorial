from dataclasses import dataclass
@dataclass
class Config:
    # 训练参数
    max_lr:int = 1e-5
    min_lr:int = 1e-6
    num_steps:int = 100000
    device_id:int = 4
    batch_size:int = 32

    # wandb
    project_name:str = "GenerativeAI"
    run_name = 'VAE_CelebA'
    log_interval:int = 5
    vis_interval:int = 10
    vis_n: int = 4
    save_interval:int = 20000


    # 模型配置
    ch:int = 64
    kernel_size: int = 4
    stride:int = 2
    padding:int = 1
    latent_dim:int = 256
    # 图像配置
    data_root:str = "/home/a2023102747/.cache/kagglehub/datasets/jessicali9530/celeba-dataset/versions/2/img_align_celeba/img_align_celeba"
    img_size = 64