import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class CNN(nn.Module):
    def __init__(self, task='classification', num_classes=4, layers=None, learning_rate=0.001, 
                 dropout_rate=0.5, num_conv_layers=None, optimizer='Adam'):
        super(CNN, self).__init__()

        self.task = task
        self.layers = layers or []
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.optimizer_type = optimizer
        
        self.conv_layers = nn.ModuleList()
        in_channels = 1  

        for layer in self.layers:
            out_channels, kernel_size, stride, pooling = layer
            conv_layer = nn.Conv2d(in_channels=in_channels,
                                    out_channels=out_channels, 
                                    kernel_size=kernel_size, 
                                    stride=stride)
            self.conv_layers.append(conv_layer)
            in_channels = out_channels 
            if pooling:
                self.conv_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        
        if dropout_rate > 0:
            self.conv_layers.append(nn.Dropout(p=dropout_rate))
        self.fc_layers = nn.ModuleList()
        if self.task == 'classification':
            self.fc_layers.append(nn.Linear(self._get_conv_output_size(), num_classes))
        elif self.task == 'regression':
            self.fc_layers.append(nn.Linear(self._get_conv_output_size(), 1)) 

        self.optimizer = self._get_optimizer()

    def _get_conv_output_size(self):
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, 64, 64) 
            for layer in self.conv_layers:
                dummy_input = layer(dummy_input)
            return dummy_input.numel() 

    def forward(self, x):
        for layer in self.conv_layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):  
                x = F.relu(x)

        x = x.view(x.size(0), -1)
        for layer in self.fc_layers:
            x = layer(x)

        return x

    def _get_optimizer(self):
        if self.optimizer_type == 'Adam':
            return optim.Adam(self.parameters(), lr=self.learning_rate)
        elif self.optimizer_type == 'SGD':
            return optim.SGD(self.parameters(), lr=self.learning_rate)
        else:
            raise ValueError("Unsupported optimizer type. Use 'Adam' or 'SGD'.")


layer_config = [
    (16, 3, 1, True),  # 16 filters, 3x3 kernel, stride 1, max pooling
    (32, 3, 1, True),  
]

cnn_classification = CNN(task='classification', num_classes=4, layers=layer_config, 
                                  learning_rate=0.001, dropout_rate=0.5, optimizer='Adam')

cnn_regression = CNN(task='regression', layers=layer_config, 
                              learning_rate=0.001, dropout_rate=0.5, optimizer='SGD')
print(cnn_classification)
print(cnn_regression)
