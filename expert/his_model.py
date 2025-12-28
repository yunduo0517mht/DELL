import torch
import torch.nn as nn
from transformers import DebertaV2Tokenizer, DebertaV2Model
from torch_geometric.nn.conv import GCNConv, GATConv, SAGEConv, GINConv
from torch_geometric.data import Batch, Data
from torch_geometric.nn.norm import BatchNorm
import torch.nn.functional as func
from torch_geometric.nn.pool import global_mean_pool


#  the ZLPR loss for multi-label classification
#  https://arxiv.org/abs/2208.02955
#多标签的交叉熵损失
def multilabel_categorical_cross_entropy(y_pred, y_true):
    y_pred = (1 - 2 * y_true) * y_pred
    y_pred_neg = y_pred - y_true * 1e12
    y_pred_pos = y_pred - (1 - y_true) * 1e12
    zeros = torch.zeros_like(y_pred[..., :1])
    y_pred_neg = torch.cat([y_pred_neg, zeros], dim=-1)
    y_pred_pos = torch.cat([y_pred_pos, zeros], dim=-1)
    neg_loss = torch.logsumexp(y_pred_neg, dim=-1)
    pos_loss = torch.logsumexp(y_pred_pos, dim=-1)
    loss = neg_loss + pos_loss
    return loss.mean(0)


# the GNN encoder to encode graph information
#这个代码定义了一个图神经网络编码器。它的构造函数需要输入特征维度、隐藏层维度、单元数量、选择的图神经网络类型、丢弃率和是否使用批归一化的标志。编码器支持“四种”图神经网络结构（GCN、SAGE、GAT、GIN）。
#在初始化时，根据所选的图神经网络类型创建卷积层。如果选择的是GIN，它会使用一个包含两层线性层和ReLU激活函数的序列。接着，构建了多个卷积层和批归一化层。
#在前向传播方法中，输入数据通过每个卷积层进行处理，同时应用激活函数和丢弃操作。如果开启了批归一化，还会进行归一化处理。最后，输出经过最后一层卷积处理后的结果。
class GNNEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_unit, gnn, dropout=0.0, batch_norm=False):
        super().__init__()

        self.num_unit = num_unit
        self.dropout = dropout
        self.batch_norm = batch_norm
        assert gnn in ['GCN', 'SAGE', 'GAT', 'GIN']
        gnn_map = {
            'GCN': GCNConv,
            'SAGE': SAGEConv,
            'GAT': GATConv,
            'GIN': GINConv
        }
        Conv = gnn_map[gnn]
        if gnn != 'GIN':
            in_conv = Conv(in_dim, hidden_dim)
        else:
            in_conv = Conv(nn.Sequential(nn.Linear(in_dim, hidden_dim),
                                         nn.ReLU(),
                                         nn.Linear(hidden_dim, hidden_dim)))
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.convs.append(in_conv)

        for i in range(num_unit):
            if gnn != 'GIN':
                conv = Conv(hidden_dim, hidden_dim)
            else:
                conv = Conv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                          nn.ReLU(),
                                          nn.Linear(hidden_dim, hidden_dim)))
            bn = BatchNorm(hidden_dim)
            self.convs.append(conv)
            self.batch_norms.append(bn)

        self.activation = nn.ReLU()
#它接收输入数据`x`和边的索引`edge_index`。函数循环遍历所有卷积层（除了最后一层），对于每一层，它会：
#1. 通过卷积层处理输入`x`。2. 应用激活函数。
#3. 如果需要，进行批归一化。4. 应用 dropout，以防止过拟合。
    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index)
            x = self.activation(x)
            if self.batch_norm:
                x = self.batch_norms[i](x)
            x = func.dropout(x, p=self.dropout, training=self.training)
        x = self.convs[-1](x, edge_index)
        return x


# the main module of each expert
#该模型主要用于文本和图形数据的处理，使用了 DeBERTa V3 作为文本编码器，并结合图神经网络 (GNN) 进行图形数据的编码。
#2. **文本处理**：模型能将输入的文本数据转化为模型可以处理的格式，包括输入 ID、类型 ID 和注意力掩码。它会处理每条文本并确保长度不超过规定的最大值。
#3. **前向传播**：在 `forward` 方法中，模型首先对文本数据进行编码，然后生成文本表示。如果有文本增强，模型会结合增强后的文本表示进行处理。接着，模型还处理图形数据，并通过图神经网络生成图形表示。
#4. **预测和损失计算**：最后，模型将文本表示与图形表示结合，使用全连接层生成预测结果，并计算损失，返回预测结果和损失值。
class MyModel(nn.Module):
    def __init__(self, device, num_class, task, lm_path='microsoft/deberta-v3-large', max_length=3840,
                 text_augmentation=None, graph_augmentation=None):
        super().__init__()

        # we employ deberta-v3 as the encode lm
        # from https://huggingface.co/microsoft/deberta-v3-large
        self.tokenizer = DebertaV2Tokenizer.from_pretrained(lm_path)
        self.lm = DebertaV2Model.from_pretrained(lm_path)

        # we froze the model parameters of the encode lm
        #1. 禁止梯度计算，这意味着这些参数在训练中不会更新。2. 设置一个最大长度参数，变量名为 max_length。
        #3. 创建一个图神经网络编码器（GNNEncoder），输入和输出的维度都是1024，使用2个层，类型为GIN，并设置了0.5的丢弃率（dropout）。

        for name, param in self.lm.named_parameters():
            param.requires_grad = False
        self.max_length = max_length
        self.graph_encoder = GNNEncoder(1024, 1024, 2, gnn='GIN', dropout=0.5)

        # specify the field of expert
        self.text_augmentation = text_augmentation
        self.graph_augmentation = graph_augmentation

        #本质就是，果宝机甲合体
        if text_augmentation is None:
            self.text_transfer = nn.Linear(1024, 1024)
        else:
            self.text_transfer = nn.Linear(1024 * 2, 1024)
        if graph_augmentation is None:
            self.graph_transfer = nn.Linear(1024, 1024)
        else:
            self.graph_transfer = nn.Linear(1024 * 2, 1024)

        #分类器，用了激活函数、丢弃率和线性层
        self.cls = nn.Sequential(
            nn.Linear(1024 * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_class)
        )
        self.device = device
        self.pooling = global_mean_pool

        #任务一用二分，其他是多分类
        if task == 'TASK1':
            self.loss_fn = nn.CrossEntropyLoss()
        # ZLPR loss for multi-label classification
        else:
            self.loss_fn = multilabel_categorical_cross_entropy

    # tokenize text into input_ids
    def tokenize(self, data):
        tokens = []
        for item in data:
            token = self.tokenizer.tokenize(item)
            if len(token) == 0:
                token = [self.tokenizer.pad_token_id]
            token = token[:self.max_length-2]
            tokens.append([self.tokenizer.cls_token_id] +
                          self.tokenizer.encode(token, add_special_tokens=False) +
                          [self.tokenizer.eos_token_id])
        max_length = 0
        for token in tokens:
            max_length = max(max_length, len(token))
        input_ids = []
        token_type_ids = []
        attention_mask = []
        for token in tokens:
            input_ids.append(token + [self.tokenizer.pad_token_id] * (max_length - len(token)))
            token_type_ids.append([0] * max_length)
            attention_mask.append([1] * len(token) + [0] * (max_length - len(token)))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        token_type_ids = torch.tensor(token_type_ids, dtype=torch.long)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        return {
            'input_ids': input_ids.to(self.device),
            'token_type_ids': token_type_ids.to(self.device),
            'attention_mask': attention_mask.to(self.device)
        }

    def forward(self, data):
        text = data['text']
        text_input = self.tokenize(text)
        text_reps = self.lm(**text_input).last_hidden_state.mean(dim=1)
        if self.text_augmentation is not None:
            text_augmentation = data[self.text_augmentation]
            text_augmentation_input = self.tokenize(text_augmentation)
            text_augmentation_reps = self.lm(**text_augmentation_input).last_hidden_state.mean(dim=1)
            text_reps = self.text_transfer(
                torch.cat([text_reps, text_augmentation_reps], dim=-1)
            )
        else:
            text_reps = self.text_transfer(text_reps)
        graphs = []
        for _, graph_info in enumerate(data['graph_info']):
            comment = graph_info['comment']
            comment_input = self.tokenize(comment)
            comment_reps = self.lm(**comment_input).last_hidden_state.mean(dim=1)
            if self.graph_augmentation is not None:
                graph_augmentation = graph_info[self.graph_augmentation]
                graph_augmentation_input = self.tokenize(graph_augmentation)
                graph_augmentation_reps = self.lm(**graph_augmentation_input).last_hidden_state.mean(dim=1)
                comment_reps = self.graph_transfer(
                    torch.cat([comment_reps, graph_augmentation_reps], dim=-1)
                )
            else:
                comment_reps = self.graph_transfer(comment_reps)
            x = torch.cat([text_reps[_].unsqueeze(0), comment_reps], dim=0)
            edge_index = graph_info['edge_index']
            graphs.append(Data(x=x, edge_index=edge_index).to(self.device))
        graph = Batch.from_data_list(graphs)
        reps = self.graph_encoder(graph.x, graph.edge_index)
        reps = self.pooling(reps, graph.batch)
        reps = torch.cat([text_reps, reps], dim=-1)

        pred = self.cls(reps)

        loss = self.loss_fn(pred, data['label'].to(self.device))

        return pred, loss
