"""
    神经网络搭建流程
"""

import torch
import torch.nn as nn
from torchsummary import summary # 用于打印模型参数信息

# 1. 定义神经网络类，继承nn.Module
class MyModel(nn.Module):
    # 1.1 在init方法中定义网络层, 完成初始化：父类成员，以及 神经网络搭建
    def __init__(self):
        # 1.1 初始化父类成员
        super().__init__()

        # 1.2 搭建神经网络
        # 隐藏层1
        self.linear1 = nn.Linear(3, 3) # 3个输入特征，3个输出特征
        # 隐藏层2
        self.linear2 = nn.Linear(3, 2) # 3个输入特征，2个输出特征
        # 输出层
        self.output = nn.Linear(2, 2) # 2个输入特征，2个输出特征

        # 1.3 对隐藏层进行参数初始化
        # 隐藏层1
        nn.init.xavier_uniform_(self.linear1.weight) # Xavier均匀分布初始化
        nn.init.zeros_(self.linear1.bias)
        # 隐藏层2
        nn.init.kaiming_normal_(self.linear2.weight) # Kaiming正态分布初始化
        nn.init.zeros_(self.linear2.bias)

    # 1.2 定义前向传播方法: 输入层-->隐藏层1-->隐藏层2-->输出层-->输出
    def forward(self, x):
        # 定义前向传播过程
        x = self.linear1(x) # 加权求和
        x = torch.sigmoid(x) # 激活函数
        # x = torch.sigmoid(self.linear1(x))

        x = self.linear2(x)
        x = torch.relu(x)
        # x = torch.relu(self.linear2(x))

        x = self.output(x)
        # dim=-1表示按行计算, dim=0表示按列计算
        x = torch.softmax(x, dim=-1)  # 修改此处，避免重复调用self.output

        return x
    
# 2. 测试神经网络搭建
def train():
    # 检查是否有可用的GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 2.1 创建模型对象
    model = MyModel().to(device)  # 将模型移到指定设备
    # 2.2 打印模型参数信息
    # print(f'model: {model}')
    # summary(model, input_size=(3,)) # 输入特征维度为3

    # 2.3 创建数据集样本
    data = torch.randn(size=(5, 3)).to(device) # batch_size=5, 输入特征维度=3，并将数据移到指定设备
    # print(f'data: {data}')
    # print(f'data.shape: {data.shape}')
    # print(f'data.requires_grad: {data.requires_grad}') # requires_grad: 是否需要计算梯度,默认Falsedasndshi

    # 2.4 调用模型，进行模型训练
    output = model(data) # 前向传播，输出结果为5*2
    # print(f'output: {output}')
    # print(f'output.shape: {output.shape}')
    # print(f'output.requires_grad: {output.requires_grad}')

    # 2.5 计算 和 查看模型参数
    print("---------- 计算模型参数 ------------")
    # 打印模型的所有参数
    summary(model, input_size=(5, 3))

    print("---------- 查看模型参数 ------------")
    for name, param in model.named_parameters(): # 遍历模型中的所有参数, 返回参数的名称和参数本身
        print(f'name: {name}\nparam: {param}\n')
        # print(f'param.shape: {param.shape}')


if __name__ == '__main__':
    train()