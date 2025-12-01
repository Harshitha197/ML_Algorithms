class MultiLabelCNN(nn.Module):
    def __init__(self, num_classes=10, max_digits=5, dropout_rate=0.5, input_channels=1, conv_layers=3):

        super(MultiLabelCNN, self).__init__()
        
        # Input validation
        if not 0 <= dropout_rate <= 1:
            raise ValueError("Dropout rate must be between 0 and 1")
        if not 2 <= conv_layers <= 4:
            raise ValueError("Number of conv layers must be between 2 and 4")
            
        self.conv_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        channels = [input_channels, 32, 64, 128, 256]
        
        for i in range(conv_layers):
            self.conv_layers.append(
                nn.Conv2d(channels[i], channels[i+1], kernel_size=3, stride=1, padding=1)
            )
            self.batch_norms.append(nn.BatchNorm2d(channels[i+1]))
        
        self._to_linear = self._get_conv_output_size(input_channels, conv_layers)
        
        self.fc1 = nn.Linear(self._to_linear, 256)
        self.fc2 = nn.Linear(256, max_digits * num_classes)
        
        self.dropout = nn.Dropout(dropout_rate)
        
        self.max_digits = max_digits
        self.num_classes = num_classes
        self.conv_layers_count = conv_layers
        
    def _get_conv_output_size(self, input_channels, conv_layers):
        # Helper function to calculate the size of flattened features
        x = torch.randn(1, input_channels, 28, 28)  # Assuming 28x28 input size
        for i in range(conv_layers):
            x = F.max_pool2d(
                F.relu(self.batch_norms[i](self.conv_layers[i](x))),2)
        return x.numel() // x.size(0)
        
    def forward(self, x):
        for i in range(self.conv_layers_count):
            x = self.conv_layers[i](x)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.max_pool2d(x, 2)
            x = self.dropout(x)
        
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        x = x.view(-1, self.max_digits, self.num_classes)
        return torch.sigmoid(x)

    def get_complexity(self):
        """Return model complexity metrics"""
        return {
            "conv_layers": self.conv_layers_count,
            "parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad)}
# took help from llm