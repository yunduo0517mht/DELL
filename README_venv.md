# 虚拟环境使用说明

## 项目概述
这是一个关于虚假新闻检测和社交网络分析的研究项目，包含了：
- 基于transformer的模型集成
- 社交网络生成和分析
- 文本分类和立场检测
- 实体检索和内容分析

## 虚拟环境设置

### 激活虚拟环境
在Windows系统中激活虚拟环境：
```bash
powershell -Command "& venv\Scripts\Activate.ps1"
```

或者直接运行：
```bash
venv\Scripts\activate
```

### 已安装的主要依赖包
- **torch==2.9.0** - PyTorch深度学习框架
- **transformers==4.57.1** - Hugging Face Transformer模型
- **openai==2.6.1** - OpenAI API客户端
- **pandas==2.3.3** - 数据处理和分析
- **numpy==2.3.4** - 数值计算
- **scikit-learn==1.7.2** - 机器学习库
- **nltk==3.9.2** - 自然语言处理
- **einops==0.8.1** - 张量操作
- **wikipedia==1.4.0** - Wikipedia API
- **requests==2.32.5** - HTTP请求库

### NLTK数据包
已下载的NLTK数据包：
- punkt
- punkt_tab
- averaged_perceptron_tagger
- wordnet
- stopwords

### 项目结构
```
DELL/
├── venv/                    # 虚拟环境
├── ensemble/               # 集成学习方法
├── networks/               # 网络生成
├── proxy/                  # 代理工具和检索
├── datasets/               # 数据集
├── expert/                 # 专家系统
├── requirements.txt        # 依赖包列表
└── README_venv.md         # 本说明文件
```

### 运行项目
激活虚拟环境后，可以运行项目中的Python脚本：

```bash
# 示例：读取数据
python read_example.py

# 示例：生成网络
python networks/main.py
```

### 重新安装依赖（如需要）
```bash
pip install -r requirements.txt
```

## 注意事项
1. 确保Python版本为3.13
2. 部分功能可能需要GPU支持
3. 使用OpenAI API时需要配置相应的API密钥