import torch
import torch.nn as nn

class LetNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_1 = nn.Conv2d(
            in_channels=1, # using only MNist Dataset that has only 1 channel
            out_channels=6, # from the paper, 6 feature-map as output
            kernel_size=5  
        )
        self.activ_1 = nn.ReLU()
        self.pool_1 = nn.MaxPool2d(2) # kernel of 2x2 with a stride 2

        self.conv_2 = nn.Conv2d(6,16,5)
        self.activ_2 = nn.ReLU()
        self.pool_2 = nn.MaxPool2d(2)

        self.fc1 = nn.Linear(
            in_features=256,  # ps: the MNIST image dataset is of shape 28x28
            out_features=120
        )
        self.act_fc_1 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.act_fc_2 = nn.ReLU()
        self.output = nn.Linear(84,10)
        self.act_fc_3 = nn.ReLU()

    def forward(self, x: torch.Tensor): # input shape : (batch_size, 1, 28, 28)
        _, c, h, w = x.shape
        assert h == 28 and w == 28, f"The image size should be [28,28], but got [{h},{w}]"
        assert c == 1, f"Expected 1 input channel, but got {c}"

        y = self.conv_1(x) # (batch_size, 1, 28, 28) -> (batch_size, 6, 24, 24)
        y = self.activ_1(y)
        y = self.pool_1(y) # (batch_size, 6, 12, 12)
        y = self.conv_2(y) # (batch_size, 6, 12, 12) -> (batch_size, 16, 8, 8)
        y = self.activ_2(y)
        y = self.pool_2(y) # (batch_size, 16, 4, 4)

        y = y.contiguous().view(y.shape[0], -1) # (batch_size, 16 * 4 * 4)

        y = self.act_fc_1(self.fc1(y)) # (batch_size, 16 * 4 * 4) -> (batch_size, 120)
        y = self.act_fc_2(self.fc2(y)) # (batch_size, 120) -> (batch_size, 84)
        y = self.act_fc_3(self.output(y)) # (batch_size, 84) -> (batch_size, 10)
        return y



