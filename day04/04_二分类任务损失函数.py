"""
公式：
    loss = -y * log(y_pred) - (1 - y) * log(1 - y_pred)
"""

import torch
import torch.nn as nn

# 1. 定义函数, 二分类交叉熵损失
def dem01():
    # 1. 设置真实值
    y_true = torch.tensor([[0, 1, 0]], dtype=torch.float) # 判断类别，0或1

    # 2. 设置预测值
    y_pred = torch.tensor([[0.6901, 0.5432, 0.2639]])

    # 3. 创建二分类交叉熵损失函数对象
    criterion = nn.BCELoss() # 平均损失
    loss = criterion(y_pred, y_true)
    print(f'损失值: {loss}')


# 2. 测试
if __name__ == '__main__':
    dem01()