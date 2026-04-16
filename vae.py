import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config
from einops import rearrange
class VAEEncoder(nn.Module):
    def __init__(self, config:Config):
        super(VAEEncoder, self).__init__()
        self.downs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=3 if i==0 else config.ch *i,# i==0,3 i==1 ch
                        out_channels=config.ch *(i+1),# i==0,ch i==1,2*ch
                        kernel_size = config.kernel_size,# 4 or 3
                        stride = config.stride,# 2
                        padding = config.padding, # 1
                     ),
                    nn.BatchNorm2d(config.ch *(i+1)),
                    nn.ReLU(),
                )
                for i in range(4)
            ]
        )
    
    def forward(self,x:torch.FloatTensor)->torch.FloatTensor:
        for down in self.downs:
            x = down(x)
            # print(x.shape) 
        return x
    
class VAEDecoder(nn.Module):
    def __init__(self, config:Config):
        super(VAEDecoder, self).__init__()
        self.ups = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConvTranspose2d(
                        in_channels=config.ch *(i+1),# i==0,3 i==1 ch
                        out_channels=3 if i==0 else config.ch *(i),# i==0,ch i==1,2*ch
                        kernel_size = config.kernel_size,# 4 or 3
                        stride = config.stride,# 2
                        padding = config.padding, # 1
                     ),
                    nn.Identity() if i==0 else nn.BatchNorm2d(config.ch *(i)),
                    nn.Sigmoid() if i==0 else nn.ReLU()
                )
                for i in reversed(range(4))
            ]
        )

    def forward(self,x:torch.FloatTensor)->torch.FloatTensor:
        for up in self.ups:
            x = up(x)
            # print(x.shape) 
        return x
        

class VAE(nn.Module):
    def __init__(self, config:Config):
        super(VAE,self).__init__()
        self.encoder = VAEEncoder(config)

        with torch.no_grad():
            dummy_input = torch.randn(1,3,config.img_size,config.img_size)
            dummy_output = self.encoder(dummy_input)
            b,c,h,w = dummy_output.shape
            feature_dim = c*h*w

        self.mu_proj = nn.Linear(feature_dim,config.latent_dim)
        self.log_var_proj = nn.Linear(feature_dim,config.latent_dim)
        self.feature_proj = nn.Linear(config.latent_dim, feature_dim)
        self.decoder = VAEDecoder(config)
        
    def forward(self,x:torch.FloatTensor)->torch.FloatTensor:
        x = self.encoder(x)

        # 特征图大小
        b,c,h,w = x.shape
        x_flatten = rearrange(x, 'b c h w-> b (c h w)')# b c*h*w
        
        # 重参数化
        mu = self.mu_proj(x_flatten)# b latent_dim
        log_var = self.log_var_proj(x_flatten)
        z = self._reparmeterize(mu, log_var)
        
        z = self.feature_proj(z)# b feature_dim
        z = rearrange(z, 'b (c h w)-> b c h w',b=b,c=c,h=h,w=w)

        out = self.decoder(z)
        return out,mu,log_var

    def _reparmeterize(self, mu:torch.FloatTensor, log_var:torch.FloatTensor)->torch.FloatTensor:
        # std : flatten tensor b d
        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)
        return eps.mul(std).add_(mu)

def vae_loss(x:torch.FloatTensor,recon_x:torch.FloatTensor, mu:torch.FloatTensor, log_var:torch.FloatTensor)->torch.FloatTensor:
    # x: b c h w
    recon_loss = F.mse_loss(recon_x,x,reduction='sum')
    kl_loss = 0.5*torch.sum(log_var.exp()+mu**2-log_var-1)
    return recon_loss + kl_loss

if __name__ == '__main__':
    config = Config()
    # encoder = VAEEncoder(config)
    # x = torch.randn(1,3,config.img_size,config.img_size)
    # out = encoder(x)
    # decoder = VAEDecoder(config)
    # out = decoder(out)
    vae = VAE(config)
    x = torch.randn(1,3,config.img_size,config.img_size)
    out = vae(x)