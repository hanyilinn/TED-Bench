import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math, copy, time
from torch.autograd import Variable
import matplotlib.pyplot as plt
def weights_init(m):
    if isinstance(m, nn.Conv1d):
        torch.nn.init.kaiming_uniform_(m.weight, mode='fan_in')
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)


class FCNN(nn.Module):
    def __init__(self):
        super(FCNN, self).__init__()

        self.fc1 = nn.Linear(512, 512)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.3)

        self.fc2 = nn.Linear(512, 512)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(p=0.3)

        self.fc3 = nn.Linear(512, 512)
        self.relu3 = nn.ReLU()
        self.drop3 = nn.Dropout(p=0.3)

        self.fc4 = nn.Linear(512, 512)
        self.relu4 = nn.ReLU()
        self.drop4 = nn.Dropout(p=0.3)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.drop1(x)

        x = self.fc2(x)
        x = self.relu2(x)
        x = self.drop2(x)

        x = self.fc3(x)
        x = self.relu3(x)
        x = self.drop3(x)

        x = self.fc4(x)
        # x = self.relu4(x)
        # x = self.drop4(x)

        return x
class AEnet(nn.Module):
    def __init__(self):
        super(AEnet, self).__init__()

        self.c1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.b1 = nn.BatchNorm1d(num_features=32)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.3)

        self.c2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=9, stride=2, padding=4)
        self.b2 = nn.BatchNorm1d(num_features=64)
        self.relu2 = nn.ReLU()

        self.c3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=9, stride=2, padding=4)
        self.b3 = nn.BatchNorm1d(num_features=128)
        self.relu3 = nn.ReLU()

        self.c4 = nn.ConvTranspose1d(128, 64, kernel_size=9, stride=2, padding=4, output_padding=1)
        self.b4 = nn.BatchNorm1d(num_features=64)
        self.relu4 = nn.ReLU()

        self.c5 = nn.ConvTranspose1d(128, 32, kernel_size=9, stride=2, padding=4, output_padding=1)
        self.b5 = nn.BatchNorm1d(num_features=32)
        self.relu5 = nn.ReLU()

        self.c6 = nn.ConvTranspose1d(64, 1, kernel_size=9, stride=2, padding=4, output_padding=1)
        self.f1 = nn.Linear(64 * 128, 1024)

    def forward(self, x):
        x1 = self.c1(x)
        x1 = self.b1(x1)
        x1 = self.relu1(x1)
        x1 = self.drop1(x1)

        x2 = self.c2(x1)
        x2 = self.b2(x2)
        x2 = self.relu2(x2)
        x2 = self.drop1(x2)

        x3 = self.c3(x2)
        x3 = self.b3(x3)
        x3 = self.relu3(x3)
        x3 = self.drop1(x3)

        x4 = self.c4(x3)
        x4 = self.b4(x4)
        x4 = self.relu4(x4)
        x4 = self.drop1(x4)
        x4 = torch.cat((x2, x4), dim=1)

        x5 = self.c5(x4)
        x5 = self.b5(x5)
        x5 = self.relu5(x5)
        x5 = self.drop1(x5)
        x5 = torch.cat((x1, x5), dim=1)

        x = self.c6(x5)
        # x = self.b4(x)


        out = x.view(x.size(0), -1)
        #out = self.f1(out)

        return out


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Sequential(nn.Conv1d(in_planes, in_planes // 2, 1, bias=False),
                                nn.ReLU(),
                                nn.Conv1d(in_planes // 2, in_planes, 1, bias=False))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        y =  self.sigmoid(out)
        return x * y.expand_as(x)

class SFCNN_M(nn.Module):
    def __init__(self):
        super(SFCNN_M, self).__init__()

        self.c1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.b1 = nn.BatchNorm1d(num_features=32)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.1)

        self.c2 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.b2 = nn.BatchNorm1d(num_features=32)
        self.relu2 = nn.ReLU()

        self.c3 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=2, padding=4)
        self.b3 = nn.BatchNorm1d(num_features=32)
        self.relu3 = nn.ReLU()

        self.c4 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=9, stride=2, padding=4)
        self.b4 = nn.BatchNorm1d(num_features=64)
        self.relu4 = nn.ReLU()

        #self.rnn = nn.GRU(input_size=32, hidden_size=32, num_layers=1, batch_first=True, bidirectional = True)


        self.fc1 = nn.Linear(32 * 64, 512)
        self.relu5 = nn.ReLU()
        self.drop5 = nn.Dropout(p=0.1)

        self.fc2 = nn.Linear(512, 512)
        self.relu6 = nn.ReLU()
        self.drop6 = nn.Dropout(p=0.1)

        self.fc3 = nn.Linear(512, 512)
        self.relu7 = nn.ReLU()
        self.drop7 = nn.Dropout(p=0.1)

        self.fc4 = nn.Linear(512, 512)
    def forward(self, x):
        x = self.c1(x)
        x = self.b1(x)
        x = self.relu1(x)
        x = self.drop1(x)

        x = self.c2(x)
        x = self.b2(x)
        x = self.relu2(x)
        x = self.drop1(x)

        x = self.c3(x)
        x = self.b3(x)
        x = self.relu3(x)
        x = self.drop1(x)
        #
        # x = self.c4(x)
        # x = self.b4(x)
        #x = x.permute(0, 2, 1)
        #x,_ = self.rnn(x.permute(0, 2, 1))
        #x = x.permute(0, 2, 1)

        x = x.reshape(x.size(0), -1)
        x = self.drop5(x)
        x = self.fc1(x)
        x = self.relu5(x)
        x = self.drop5(x)

        x = self.fc2(x)
        x = self.relu6(x)
        x = self.drop6(x)

        x = self.fc3(x)

        return x


class SFCNN(nn.Module):
    def __init__(self):
        super(SFCNN, self).__init__()

        self.c1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.b1 = nn.BatchNorm1d(num_features=32)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.1)

        self.c2 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.b2 = nn.BatchNorm1d(num_features=32)
        self.relu2 = nn.ReLU()

        self.c3 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.b3 = nn.BatchNorm1d(num_features=32)
        self.relu3 = nn.ReLU()

        self.c4 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=9, stride=1, padding=4)
        self.b4 = nn.BatchNorm1d(num_features=64)
        self.relu4 = nn.ReLU()

        #self.rnn = nn.GRU(input_size=32, hidden_size=32, num_layers=1, batch_first=True, bidirectional = True)


        self.fc1 = nn.Linear(32 * 512, 512)
        self.relu5 = nn.ReLU()
        self.drop5 = nn.Dropout(p=0.1)

        self.fc2 = nn.Linear(512, 512)
        self.relu6 = nn.ReLU()
        self.drop6 = nn.Dropout(p=0.1)

        self.fc3 = nn.Linear(512, 512)
        self.relu7 = nn.ReLU()
        self.drop7 = nn.Dropout(p=0.1)

        self.fc4 = nn.Linear(512, 512)
    def forward(self, x):
        x = self.c1(x)
        x = self.b1(x)
        x = self.relu1(x)
        x = self.drop1(x)

        x = self.c2(x)
        x = self.b2(x)
        x = self.relu2(x)
        x = self.drop1(x)

        x = self.c3(x)
        x = self.b3(x)
        x = self.relu3(x)
        x = self.drop1(x)
        #
        # x = self.c4(x)
        # x = self.b4(x)
        #x = x.permute(0, 2, 1)
        #x,_ = self.rnn(x.permute(0, 2, 1))
        #x = x.permute(0, 2, 1)

        x = x.reshape(x.size(0), -1)
        x = self.drop5(x)
        x = self.fc1(x)
        x = self.relu5(x)
        x = self.drop5(x)

        x = self.fc2(x)
        x = self.relu6(x)
        x = self.drop6(x)

        x = self.fc3(x)

        return x


class SCNN(nn.Module):
    def __init__(self):
        super(SCNN, self).__init__()

        self.c1 = nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.b1 = nn.BatchNorm1d(num_features=64)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.1)

        self.c2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.b2 = nn.BatchNorm1d(num_features=64)
        self.relu2 = nn.ReLU()

        self.c3 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.b3 = nn.BatchNorm1d(num_features=64)
        self.relu3 = nn.ReLU()

        self.c4 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.b4 = nn.BatchNorm1d(num_features=64)
        self.relu4 = nn.ReLU()

        self.f1 = nn.Linear(64 * 512, 512)

    def forward(self, x):
        x = self.c1(x)
        x = self.b1(x)
        x = self.relu1(x)
        x = self.drop1(x)

        x = self.c2(x)
        x = self.b2(x)
        x = self.relu2(x)
        x = self.drop1(x)

        x = self.c3(x)
        x = self.b3(x)
        x = self.relu3(x)
        x = self.drop1(x)
        #
        x = self.c4(x)
        x = self.b4(x)
        x = self.relu4(x)
        x = self.drop1(x)

        out = x.view(x.size(0), -1)
        out = self.f1(out)

        return out

class CRNN(nn.Module):
    def __init__(self):
        super(CRNN, self).__init__()

        self.c1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.b1 = nn.BatchNorm1d(num_features=32)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.1)

        self.c2 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.b2 = nn.BatchNorm1d(num_features=32)
        self.relu2 = nn.ReLU()

        self.c3 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.b3 = nn.BatchNorm1d(num_features=32)
        self.relu3 = nn.ReLU()

        self.c4 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, stride=1, padding=4)
        self.b4 = nn.BatchNorm1d(num_features=32)
        self.relu4 = nn.ReLU()

        self.p1 = nn.AvgPool1d(kernel_size=2)
        self.p2 = nn.AvgPool1d(kernel_size=2)

        self.rnn = nn.GRU(input_size=32, hidden_size=32, num_layers=1, batch_first=True, bidirectional=True)
        self.f1 = nn.Linear(64 * 512, 512)

    def forward(self, x):
        x = self.c1(x)
        x = self.b1(x)
        x = self.relu1(x)
        x = self.drop1(x)

        x = self.c2(x)
        x = self.b2(x)
        x = self.relu2(x)
        x = self.drop1(x)

        #x = self.p1(x)


        x = self.c3(x)
        x = self.b3(x)
        x = self.relu3(x)
        x = self.drop1(x)


        #x = self.p2(x)
        #
        x, _ = self.rnn(x.permute(0, 2, 1))
        out = x.reshape(x.size(0), -1)
        out = self.drop1(out)
        out = self.f1(out)

        return out

class RNN(nn.Module):
    def __init__(self):
        super(RNN, self).__init__()
        self.rnn = nn.LSTM(input_size=1, hidden_size=1, num_layers=1, batch_first=True)
        self.f1 = nn.Linear(512, 512)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(p=0.3)

        self.f2 = nn.Linear(512, 512)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(p=0.3)

        self.f3 = nn.Linear(512, 512)
        self.relu3 = nn.ReLU()
        self.drop3 = nn.Dropout(p=0.3)

    def forward(self, x):
        x = x.squeeze()
        x = x.unsqueeze(2)
        x, _ = self.rnn(x)

        x = x.reshape(x.size(0), -1)
        x = self.f1(x)
        x = self.relu1(x)
        x = self.drop1(x)

        x = self.f2(x)
        x = self.relu2(x)
        x = self.drop2(x)

        x = self.f3(x)


        return x



class Complex_CNN(nn.Module):
    def __init__(self):
        super(Complex_CNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, padding=2)
        self.b1 = nn.BatchNorm1d(num_features=32)
        self.relu = nn.ReLU()

        self.layer1_3 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_features=16),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
        )

        self.layer2_3 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_features=16),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
        )

        self.layer1_5 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=16, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=16),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
        )

        self.layer2_5 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=16, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=16),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
        )

        self.layer1_7 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=7, padding=3),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=16, kernel_size=7, padding=3),
            nn.BatchNorm1d(num_features=16),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=7, padding=3),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
        )

        self.layer2_7 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=32, kernel_size=7, padding=3),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
            nn.Conv1d(in_channels=32, out_channels=16, kernel_size=7, padding=3),
            nn.BatchNorm1d(num_features=16),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=7, padding=3),
            nn.BatchNorm1d(num_features=32),
            nn.ReLU(),
        )

        self.conv3 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=1)
        self.b3 = nn.BatchNorm1d(num_features=32)
        self.relu3 = nn.ReLU()
        self.fc = nn.Linear(32 * 512 * 3, 512)

    def forward(self, x):
        x = self.conv1(x)
        x = self.b1(x)
        x = self.relu(x)
        x_emb = x
        x1_3_skip = x
        x1_5_skip = x
        x1_7_skip = x
        x1_3 = x1_3_skip + self.layer1_3(x_emb)
        x1_5 = x1_5_skip + self.layer1_5(x_emb)
        x1_7 = x1_7_skip + self.layer1_7(x_emb)
        x2_3_skip = x1_3
        x2_5_skip = x1_5
        x2_7_skip = x1_7
        x2_3 = x2_3_skip + self.layer2_3(x1_3)
        x2_5 = x2_5_skip + self.layer2_5(x1_5)
        x2_7 = x2_7_skip + self.layer2_7(x1_7)
        emb_x = torch.cat((x2_3, x2_5, x2_7), dim=-1)

        emb_x = self.conv3(emb_x)
        emb_x = self.b3(emb_x)
        emb_x = self.relu3(emb_x)
        emb_x = emb_x.view(emb_x.size(0), -1)
        emb_x = self.fc(emb_x)

        return emb_x

class novelcnn(nn.Module):
    def __init__(self):
        super(novelcnn, self).__init__()
        self.layer0 = nn.Sequential(nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.AvgPool1d(kernel_size=2))
        self.layer1 = nn.Sequential(nn.Conv1d(in_channels=1, out_channels=64, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.AvgPool1d(kernel_size=2))

        self.layer2 = nn.Sequential(nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.AvgPool1d(kernel_size=2))
        self.layer3 = nn.Sequential(nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Dropout(0.5),
                                    nn.AvgPool1d(kernel_size=2))
        self.layer4 = nn.Sequential(nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Conv1d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Dropout(0.5),
                                    nn.AvgPool1d(kernel_size=2))
        self.layer5 = nn.Sequential(nn.Conv1d(in_channels=512, out_channels=1024, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Conv1d(in_channels=1024, out_channels=1024, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Dropout(0.5),
                                    nn.AvgPool1d(kernel_size=2))
        self.layer6 = nn.Sequential(nn.Conv1d(in_channels=1024, out_channels=2048, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Conv1d(in_channels=2048, out_channels=2048, kernel_size=3, padding=1),
                                    nn.ReLU(),
                                    nn.Dropout(0.5),
                                    nn.AvgPool1d(kernel_size=2))
        self.fc = nn.Linear(in_features=8*2048, out_features=512)
    def forward(self, input):
        #input = input.unsqueeze(1)
        x = self.layer1(input)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.fc(x.view(x.shape[0], -1))
        return x


class Novel_CNN(nn.Module):
    def __init__(self):
        super(Novel_CNN, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, padding=1)
        self.pool1 = nn.AvgPool1d(2, stride=2)
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        self.pool2 = nn.AvgPool1d(2, stride=2)
        self.conv5 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.conv6 = nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.pool3 = nn.AvgPool1d(2, stride=2)
        self.conv7 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.conv8 = nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, padding=1)
        self.pool4 = nn.AvgPool1d(2, stride=2)
        self.conv9 = nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3, padding=1)
        self.conv10 = nn.Conv1d(in_channels=512, out_channels=512, kernel_size=3, padding=1)
        self.pool5 = nn.AvgPool1d(2, stride=2)
        self.conv11 = nn.Conv1d(in_channels=512, out_channels=1024, kernel_size=3, padding=1)
        self.conv12 = nn.Conv1d(in_channels=1024, out_channels=1024, kernel_size=3, padding=1)
        self.pool6 = nn.AvgPool1d(2, stride=2)
        self.conv13 = nn.Conv1d(in_channels=1024, out_channels=2048, kernel_size=3, padding=1)
        self.conv14 = nn.Conv1d(in_channels=2048, out_channels=2048, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(2048*8, 512)
        self.drop = nn.Dropout(p=0.5)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool1(x)

        x = self.conv3(x)
        x = self.relu(x)
        x = self.conv4(x)
        x = self.relu(x)
        x = self.pool2(x)

        x = self.conv5(x)
        x = self.relu(x)
        x = self.conv6(x)
        x = self.relu(x)
        x = self.pool3(x)

        x = self.conv7(x)
        x = self.relu(x)
        x = self.conv8(x)
        x = self.relu(x)
        x = self.drop(x)
        x = self.pool4(x)

        x = self.conv9(x)
        x = self.relu(x)
        x = self.conv10(x)
        x = self.relu(x)
        x = self.drop(x)
        x = self.pool5(x)

        x = self.conv11(x)
        x = self.relu(x)
        x = self.conv12(x)
        x = self.relu(x)
        x = self.drop(x)
        x = self.pool6(x)

        x = self.conv13(x)
        x = self.relu(x)
        x = self.conv14(x)
        x = self.relu(x)
        x = self.drop(x)

        out = x.view(x.size(0), -1)
        out = self.fc(out)
        return out

class NovelCNN_SNR(nn.Module):
    def __init__(self):
        super(NovelCNN_SNR, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=2, out_channels=32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=3, padding=1)
        self.pool1 = nn.AvgPool1d(2, stride=2)
        self.conv3 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=1)
        self.pool2 = nn.AvgPool1d(2, stride=2)
        self.conv5 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.conv6 = nn.Conv1d(in_channels=128, out_channels=128, kernel_size=3, padding=1)
        self.pool3 = nn.AvgPool1d(2, stride=2)
        self.conv7 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.conv8 = nn.Conv1d(in_channels=256, out_channels=256, kernel_size=3, padding=1)
        self.pool4 = nn.AvgPool1d(2, stride=2)
        self.conv9 = nn.Conv1d(in_channels=256, out_channels=512, kernel_size=3, padding=1)
        self.conv10 = nn.Conv1d(in_channels=512, out_channels=512, kernel_size=3, padding=1)
        self.pool5 = nn.AvgPool1d(2, stride=2)
        self.conv11 = nn.Conv1d(in_channels=512, out_channels=1024, kernel_size=3, padding=1)
        self.conv12 = nn.Conv1d(in_channels=1024, out_channels=1024, kernel_size=3, padding=1)
        self.pool6 = nn.AvgPool1d(2, stride=2)
        self.conv13 = nn.Conv1d(in_channels=1024, out_channels=2048, kernel_size=3, padding=1)
        self.conv14 = nn.Conv1d(in_channels=2048, out_channels=2048, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.fc = nn.Linear(8*2048, 512)
        self.drop = nn.Dropout(p=0.5)

        self.conv_s1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=9, padding=4, stride=2)
        self.conv_s2 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, padding=4, stride=2)
        self.conv_s3 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, padding=4, stride=2)
        self.conv_s4 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, padding=4, stride=2)
        self.conv_s5 = nn.Conv1d(in_channels=32, out_channels=32, kernel_size=9, padding=4, stride=2)
        self.fc_s = nn.Linear(32*16, 1)

    def forward(self, input):
        s = input.clone()
        s = self.conv_s1(s)
        s = self.relu(s)
        s = self.conv_s2(s)
        s = self.relu(s)
        s = self.conv_s3(s)
        s = self.relu(s)
        s = self.conv_s4(s)
        s = self.relu(s)
        s = self.conv_s5(s)
        s = self.relu(s)
        s = s.view(s.size(0), -1)
        s = self.fc_s(s)

        s_copy =s.repeat(1,input.size(-1)).unsqueeze(1)
        x = torch.cat((input, s_copy), dim=-2)

        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool1(x)

        x = self.conv3(x)
        x = self.relu(x)
        x = self.conv4(x)
        x = self.relu(x)
        x = self.pool2(x)

        x = self.conv5(x)
        x = self.relu(x)
        x = self.conv6(x)
        x = self.relu(x)
        x = self.pool3(x)

        x = self.conv7(x)
        x = self.relu(x)
        x = self.conv8(x)
        x = self.relu(x)
        x = self.drop(x)
        x = self.pool4(x)

        x = self.conv9(x)
        x = self.relu(x)
        x = self.conv10(x)
        x = self.relu(x)
        x = self.drop(x)
        x = self.pool5(x)

        x = self.conv11(x)
        x = self.relu(x)
        x = self.conv12(x)
        x = self.relu(x)
        x = self.drop(x)
        x = self.pool6(x)

        x = self.conv13(x)
        x = self.relu(x)
        x = self.conv14(x)
        x = self.relu(x)
        x = self.drop(x)

        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x,s


if __name__ == '__main__':
    model = SCNN()
    x = torch.randn((100, 1,1024))
    y,s = model(x)
    print(y.shape)
    print(s.shape)