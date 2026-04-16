import os
from datetime import datetime
import glob
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, utils
from vae import *
from config import Config
from dataset import CustomDataset
from itertools import cycle
import wandb
from tqdm import tqdm
def get_device(device_id=None):
    if torch.cuda.is_available():
        if device_id is not None and device_id < torch.cuda.device_count():
            return f'cuda:{device_id}'
        elif device_id is not None:
            print(f"Warning: CUDA device {device_id} not available. "
                  f"Using default cuda:0 (total devices: {torch.cuda.device_count()})")
            return 'cuda:0'
        else:
            return 'cuda:0'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'

def train():
    config = Config()
    # 初始化记录
    wandb.init(
        project=getattr(config, "project_name"),
        name=getattr(config, "run_name"),
        config = vars(config)
    )

    # model
    device= get_device(config.device_id)
    model  = VAE(config).to(device)
    wandb.watch(model, log="gradients", log_freq=200) # 记录梯度/参数（会降低速度）
    assert device !='cpu' or torch.cuda.is_available(), "CPU 上不支持 fp16，请检查设备配置"

    # 循环迭代器
    dataset = CustomDataset(config)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True,num_workers=0, pin_memory=True)
    cycle_dataloader = cycle(dataloader)

    # 混合精度训练
    ctx = torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu',dtype=torch.float16)
    scaler = torch.amp.grad_scaler.GradScaler()

    # optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr = config.max_lr)
    # scheduler
    num_steps = config.num_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer = optimizer,
        T_max = num_steps,
        eta_min = config.min_lr
    )

    for step in tqdm(range(1,num_steps+1,1), desc="Training"):
        model.train()
        
        with ctx:
            img = next(cycle_dataloader).to(device)# b c h w
            recon_img, mu, logvar = model(img)
            loss = vae_loss(img, recon_img, mu, logvar)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        if step % config.log_interval == 0:
            lr = optimizer.param_groups[0]["lr"]
            wandb.log(
                {
                    "train/loss": float(loss.detach().cpu()),
                    "train/lr": lr,
                },
                step=step
            )

        if step % config.vis_interval == 0:
            model.eval()
            with torch.no_grad():
                # 取前 vis_n 张
                x = img[:config.vis_n].detach().float().cpu()
                x_hat = recon_img[:config.vis_n].detach().float().cpu()

                # 做一个对比网格：上面是真图，下面是重建
                grid = utils.make_grid(
                    torch.cat([x, x_hat], dim=0),
                    nrow=min(8, config.vis_n),
                    normalize=True,
                    value_range=(0, 1),
                )
                wandb.log(
                    {"train/recon_grid": wandb.Image(grid, caption="Top: input, Bottom: recon")},
                    step=step
                )
        if step % config.save_interval == 0:
            save_path = f"checkpoints/vae_step_{step}.pth"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
            print(f"Saved checkpoint: {save_path}")
    wandb.finish()
# wandb.login(
# key='your key'
# )
if __name__=='__main__':
    train()
