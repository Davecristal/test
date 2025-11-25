"""
公式: W新 = W旧 - 学习率*梯度
遇到平缓区域时, 梯度较小, 导致权重更新幅度较小, 收敛速度变慢.
可能会遇到鞍点(梯度为0, 但不是极值点), 导致优化停滞.
可能会遇到局部最小值, 导致无法找到全局最优解.
jkdhfkj
动量Momentum优化方法:
公式: St = β*St-1 + (1-β)*Gt
St: 本次的指数加权平均结果
β: 调节权重系数， 越大， 数据越平缓，历史指数移动加权平均 比重越大，  本次梯度权重越小。
St-1: 上一次的指数加权平均结果
Gt: 本次梯度
加入动量法后的梯度更新公式: W新 = W旧 - 学习率*St
"""
import torch
import torch.nn as nn


# 1. 定义函数，演示：梯度下降优化方法——>动量法(Momentum)
def demo01_momentum():
    # 1. 初始化权重参数
    w = torch.tensor([1.0], requires_grad=True, dtype=torch.float32)
    # 2. 定义损失函数
    criterion = ((w**2)/2.0)
    # 3. 定义优化器——>动量法
    optimizer = torch.optim.SGD([w], lr=0.01, momentum=0.9) # momentum=0(默认) ， 只考虑本次梯度
    # 4. 计算梯度值：梯度清零 + 反向传播 + 参数更新
    optimizer.zero_grad()  # 梯度清零
    criterion.sum().backward()  # 反向传播，计算当前梯度
    optimizer.step()  # 参数更新
    print(f'w: {w.item()}, w.grad: {w.grad.item()}')

    # 5. 重复上述步骤, 观察动量法的优化效果
    criterion = ((w**2)/2.0)
    # 5.1. 计算梯度值：梯度清零 + 反向传播 + 参数更新
    optimizer.zero_grad()  # 梯度清零
    criterion.sum().backward()  # 反向传播，计算当前梯度
    optimizer.step()  # 参数更新
    print(f'w: {w.item()}, w.grad: {w.grad.item()}\n')


def demo02_momentum():
    # 1 初始化权重参数
    w = torch.tensor([1.0], requires_grad=True, dtype=torch.float32)
    loss = ((w**2)/2.0).sum()

    # 2 实例化优化方法：adagrad优化方法
    optimizer = torch.optim.Adagrad([w], lr=0.01)

    # 3 第一次更新 计算梯度，并对参数进行更新
    optimizer.zero_grad()  # 梯度清零
    loss.backward()  # 反向传播，计算当前梯度
    optimizer.step()  # 参数更新

    print('第2次:梯度w.grad:%f, 更新后的权重:%f' % (w.grad.item(), w.detach().item()))
    # 4 第二次更新 梯度，并对参数进行更新
    # 使用更新后的参数随机选输出结果
    loss = ((w**2)/2.0).sum()
    optimizer.zero_grad()  # 梯度清零
    loss.backward()  # 反向传播，计算当前梯度
    optimizer.step()  # 参数更新
    print('第2次:梯度w.grad:%f, 更新后的权重:%f' % (w.grad.item(), w.detach().item()))



if __name__ == '__main__':
    demo01_momentum()
    demo02_momentum()



