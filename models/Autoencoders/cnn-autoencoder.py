import torch
import torch.nn as nn

class CnnAutoencoder(nn.Module):
    def __init__(self, num_conv_layers=2, filters_per_layer=[16, 32], latent_dim=64):
        super(CnnAutoencoder, self).__init__()
        self.encoder = self.build_encoder(num_conv_layers, filters_per_layer)
        self.decoder = self.build_decoder(num_conv_layers, filters_per_layer, latent_dim)

    def build_encoder(self, num_layers, filters):
        layers = []
        in_channels = 1 
        for i in range(num_layers):
            layers.append(nn.Conv2d(in_channels, filters[i], kernel_size=3, padding=1)) 
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))  
            in_channels = filters[i]
        return nn.Sequential(*layers)

    def build_decoder(self, num_layers, filters, latent_dim):
        layers = []
        in_channels = filters[-1]  
        for i in reversed(range(num_layers)):
            layers.append(nn.ConvTranspose2d(in_channels, filters[i], kernel_size=2, stride=2))  
            layers.append(nn.ReLU())
            layers.append(nn.Conv2d(filters[i], filters[i], kernel_size=3, padding=1)) 
            in_channels = filters[i]
        layers.append(nn.Conv2d(filters[0], 1, kernel_size=3, padding=1)) 
        return nn.Sequential(*layers)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, x):
        return self.decoder(x)

    def forward(self, x):
        latent = self.encode(x)
        reconstructed = self.decode(latent)
        return reconstructed


