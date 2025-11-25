import torch
import torch.nn as nn

# MSE: 均方误差损失: nn.MSELoss()
def dem01():
    # 1. 设置真实值
    y_true = torch.tensor([[2.5, 0.0, 2.0]], dtype=torch.float) # 回归问题，真实值可以是任意实数

    # 2. 设置预测值
    y_pred = torch.tensor([[3.0, -0.5, 2.0]], dtype=torch.float, requires_grad=True)

    # 3. 创建均方误差损失函数对象
    criterion = nn.MSELoss() # 平均损失
    loss = criterion(y_pred, y_true)
    print(f'损失值: {loss}')

# MAE: 平均绝对误差损失: nn.L1Loss()
def dem02():
    # 1. 创建真实值
    y_true = torch.tensor([[2.5, 0.0, 2.0]], dtype=torch.float) # 回归问题，真实值可以是任意实数

    # 2. 创建预测值
    y_pred = torch.tensor([[3.0, -0.5, 2.0]], dtype=torch.float, requires_grad=True)
    # 3. 创建平均绝对误差损失函数对象
    criterion = nn.L1Loss() # 平均损失
    loss = criterion(y_pred, y_true)
    print(f'损失值: {loss}')



if __name__ == '__main__':
    dem01()
    dem02()