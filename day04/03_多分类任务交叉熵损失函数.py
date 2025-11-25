"""
损失函数介绍：
    损失函数也叫成本函数， 目标函数， 代价函数，误差函数，就是用来衡量 模型的好坏(模型的拟合情况)的。
    分类：
        1、分类问题:
        多分类交叉熵损失: nn.CrossEntropyLoss()
        二分类交叉熵损失: nn.BCELoss()

    2、回归问题:
        MSE: 均方误差损失: nn.MSELoss()
        MAE: 平均绝对误差损失: nn.L1Loss()
        SmmoothL1: 平滑L1损失: nn.SmoothL1Loss()

多分类交叉熵损失: CrossEntropyLoss
    设计思路:
        Loss = -Σylog(Sf(x))
"""

import torch
import torch.nn as nn

# 1. 定义函数, 多分类交叉熵损失
def dem01():
    # 1.1 创建预测值张量，模拟神经网络的输出
    # 假设有3个样本，每个样本有4个类别的预测分数(未经过softmax)
    # y_true = torch.tensor([[0, 1, 0], [1, 0, 0]], dtype=torch.float)
    y_true = torch.tensor([1, 2])  # 真实类别的索引形式

    # 1.2 手动创建样本的预测值f(x)
    y_pred = torch.tensor([[0.1, 0.8, 0.1],
                           [0.7, 0.2, 0.1]], dtype=torch.float, requires_grad=True)
    
    # 1.3 创建多分类交叉熵损失函数对象
    criterion = nn.CrossEntropyLoss() # 平均损失

    # 1.4 计算损失值
    loss = criterion(y_pred, y_true)
    print(f'损失值: {loss}')


# 2. 测试
if __name__ == '__main__':
    dem01()

    
