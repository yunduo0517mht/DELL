import torch

# 加载 .pt 文件
# file_path = 'D:\桌面\work\code\DELL-main(主题一版） - 副本\expert/4.11(86)results\TASK1_Pheme_intent_None_test.pt'  # 替换为你的 .pt 文件路径
# file_path = 'D:\桌面\work\code\DELL-main(主题一版） - 副本\expert/4.11(86)results\TASK1_Pheme_intent_None_val.pt'  # 替换为你的 .pt 文件路径
# file_path = 'D:\桌面\work\code\DELL-main(主题一版） - 副本\expert/4.11(86)results\TASK1_Pheme_None_None_test.pt'
# file_path = 'D:\桌面\work\code\DELL-main(主题一版） - 副本\expert/4.11(86)results\TASK1_Pheme_None_None_val.pt'
data = torch.load(file_path)

# 检查文件内容
if isinstance(data, dict):
    print("文件是一个字典，包含以下键：")
    for key in data.keys():
        print(f"- {key}")
    print("\n字典内容：")
    print(data)
elif isinstance(data, torch.Tensor):
    print("文件是一个张量，形状为：", data.shape)
    print("\n张量内容：")
    print(data)
else:
    print("文件内容类型：", type(data))
    print("\n文件内容：")
    print(data)