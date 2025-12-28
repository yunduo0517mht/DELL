import torch
from torch.utils.data import Dataset, DataLoader, Sampler

# 示例数据集
class MyDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        print(f"Fetching index: {index}")  # 调试输出
        return self.data[index]

# 自定义采样器
class MySampler(Sampler):
    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)

# 创建数据集和采样器
data = [i for i in range(10)]  # 示例数据
dataset = MyDataset(data)
test_indices = [1, 3, 5, 7, 9]  # 选择的测试索引
test_sampler = MySampler(test_indices)

# 创建 DataLoader
batch_size = 2
test_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=None, sampler=test_sampler)

# 迭代 DataLoader
for i, batch in enumerate(test_loader):
    print(f"Batch {i}: {batch}")