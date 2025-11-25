"""
近30天, 天气分布情况
"""

import torch
import matplotlib.pyplot as plt

ELEMENT_NUMBER = 30 # 元素个数, 30天


# 1、实际平均温度
def dem01():
    # 固定随机数种子, 0代表固定种子，1代表不固定
    torch.manual_seed(0)
    # 产生30天的随机温度
    temperature = torch.rand(size=[ELEMENT_NUMBER, ]) * 10
    # print(temperature)
    # 绘制平均温度
    days = torch.arange(1, ELEMENT_NUMBER + 1, 1)
    plt.plot(days, temperature, color='r')
    plt.scatter(days, temperature)
    plt.show()


def dem02(beta):
    # 固定随机数种子, 0代表固定种子，1代表不固定
    torch.manual_seed(0)
    # 产生30天的随机温度
    temperature = torch.rand(size=[ELEMENT_NUMBER, ]) * 10
    # print(temperature)

    exp_weight_avg = []
    # idx从1开始
    for idx, temp in enumerate(temperature, 1):
        # 第一个元素的EWA值等于自身
        if idx == 1:
            exp_weight_avg.append(temp)
            continue
        new_temp = exp_weight_avg[idx - 2] * beta + temp * (1 - beta)
        exp_weight_avg.append(new_temp)

    # 绘制平均温度
    days = torch.arange(1, ELEMENT_NUMBER + 1, 1)
    plt.plot(days, exp_weight_avg, color='r')
    plt.scatter(days, temperature)
    plt.show()



if __name__ == '__main__':
    dem01()      # 不考虑权重系数，值越小，数据越陡
    dem02(0.5)   # 考虑权重系数，值越小，数据越陡
    dem02(0.9)   # 考虑权重系数，值越大，数据越平缓
