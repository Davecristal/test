"""
    演示参数初始化的7种方式
    参数初始化的目的：
        1. 防止梯度消失 或者 梯度爆炸
        2. 提高收敛速度
        3. 打破对称性
"""
import torch.nn as nn

# 1. 均匀分布随机初始化
def dem01():
    # 1. 创建1个线性层，输入维度5，输出维度3
    linear = nn.Linear(5, 3)
    # 2. 对权重(w)进行随机初始化，从0-1均匀分布产生参数
    nn.init.uniform_(linear.weight)
    # 3. 对偏置(b)进行随机初始化，从0-1均匀分布产生参数
    nn.init.uniform_(linear.bias)
    # 4. 打印权重和偏置
    print("权重:", linear.weight.data) # .data 获取张量的值
    print("偏置:", linear.bias.data)

# 2. 固定初始化
def dem02():
    # 1. 创建1个线性层，输入维度5，输出维度3
    linear = nn.Linear(5, 3)
    # 2. 对权重(w)进行固定初始化，全部初始化为固定值3
    nn.init.constant_(linear.weight, 3)
    # 3. 对偏置(b)进行固定初始化，全部初始化为固定值3
    nn.init.constant_(linear.bias, 3)
    # 4. 打印权重和偏置
    print("权重:", linear.weight.data) # .data 获取张量的值
    print("偏置:", linear.bias.data)

# 3. 全零初始化
def dem03():
    # 1. 创建1个线性层，输入维度5，输出维度3
    linear = nn.Linear(5, 3)
    # 2. 对权重(w)进行初始化，全0初始化
    nn.init.zeros_(linear.weight)
    # 3. 对偏置(b)进行初始化，全0初始化
    nn.init.zeros_(linear.bias)
    # 4. 打印权重和偏置
    print("权重:", linear.weight.data)
    print("偏置:", linear.bias.data)

# 4. 全1初始化
def dem04():
    # 1. 创建1个线性层，输入维度5，输出维度3
    linear = nn.Linear(5, 3)
    # 2. 对权重(w)进行初始化，全1初始化
    nn.init.ones_(linear.weight)
    # 3. 对偏置(b)进行初始化，全1初始化
    nn.init.ones_(linear.bias)
    # 4. 打印权重和偏置
    print("权重:", linear.weight.data)
    print("偏置:", linear.bias.data)

# 5. 随机正态分布初始化
def dem05():
    # 1. 创建1个线性层，输入维度5，输出维度3
    linear = nn.Linear(5, 3)
    # 2. 对权重(w)进行初始化，随机正态分布初始化
    nn.init.normal_(linear.weight)
    # 3. 对偏置(b)进行初始化，随机正态分布初始化
    nn.init.normal_(linear.bias)
    # 4. 打印权重和偏置
    print("权重:", linear.weight.data)
    print("偏置:", linear.bias.data)

# 6. kaiming初始化（适用于ReLU激活函数）
def dem06():
    # 1. 创建1个线性层，输入维度5，输出维度3
    linear = nn.Linear(5, 3)
    # 2. 对权重(w)进行kaiming初始化

    # kaiming正态分布初始化
    # nn.init.kaiming_normal_(linear.weight)

    # kaiming均匀分布初始化
    nn.init.kaiming_uniform_(linear.weight)

    # 3. 对偏置(b)进行初始化，全部初始化为0
    nn.init.zeros_(linear.bias)
    # 4. 打印权重和偏置
    print("权重:", linear.weight.data)
    print("偏置:", linear.bias.data)

# 7. xavier初始化（适用于tanh激活函数）
def dem07():
    # 1. 创建1个线性层，输入维度5，输出维度3
    linear = nn.Linear(5, 3)
    # 2. 对权重(w)进行xavier初始化

    # xavier正态分布初始化
    nn.init.xavier_normal_(linear.weight)

    # xavier均匀分布初始化
    # nn.init.xavier_uniform_(linear.weight)

    # 3. 对偏置(b)进行初始化，全部初始化为0
    nn.init.zeros_(linear.bias)
    # 4. 打印权重和偏置
    print("权重:", linear.weight.data)
    print("偏置:", linear.bias.data)


# 测试
if __name__ == "__main__":
    # dem01() # 均匀分布初始化
    # dem02() # 固定初始化
    # dem03() # 全0初始化
    # dem04() # 全1初始化
    # dem05() # 随机正态分布初始化
    # dem06() # kaiming初始化
    dem07() # xavier初始化