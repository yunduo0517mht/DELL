from random import random
import numpy as np
A = np.random.randint(0,10,size=100)
B = np.random.randint(0,10,size=100)
fin_A=A[~np.isin(A,B)]
print(fin_A)
import numpy as np

# 设置随机种子以便结果可重复
np.random.seed(42)

# 创建两个长度为100的随机一维数组A和B，元素为0到9之间的整数
A = np.random.randint(0, 100, size=100)
B = np.random.randint(0, 100, size=100)

# 输出原始数组A和B
print("原始数组A:", A)
print("原始数组B:", B)

# 从数组A中移除与数组B重复的项
A_final = A[~np.isin(A, B)]

# 输出最终的数组A
print("移除重复项后的数组A:", A_final)