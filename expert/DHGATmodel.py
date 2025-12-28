import os

import torch
import numpy

print(torch.__version__)
import torch_geometric
from torch_geometric.nn import global_mean_pool, GATv2Conv

print(f"torch_geometric version: {torch_geometric.__version__}")
import torch
import torch.nn as nn
import torch.nn.functional as F
from openai import OpenAI
from transformers import DebertaV2Tokenizer, DebertaV2Model
from torch_geometric.nn.conv import GCNConv, GATConv, SAGEConv, GINConv
from torch_geometric.data import Batch, Data
from torch_geometric.nn.norm import BatchNorm
import torch.nn.functional as func
from torch_geometric.nn.pool import EdgePooling


#  the ZLPR loss for multi-label classification
#  https://arxiv.org/abs/2208.02955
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

class DHGAT_Layer(torch.nn.Module):
    def __init__(self, input_size, output_size, decision_size, decision_key):
        super().__init__()
        self.gat = GATv2Conv(input_size,
                             output_size,
                             heads=1,
                             dropout=0.5)
        #利用GAT生成三个选项的概率
        self.decision = GATv2Conv(input_size,
                                  decision_size,
                                  heads=1,
                                  dropout=0.5)

        self.n_decisions = decision_size
        self.input_size = input_size
        self.output_size = output_size
        self.decision_key = decision_key

    def forward(self, x, edge_index_dict):
        decision_logits = self.decision(x, edge_index_dict[self.decision_key])
        # 自适应温度调整
        tau = max(0.5, 1.0 - 0.01 * torch.tensor(self.training).float())
        decisions = F.gumbel_softmax(decision_logits, tau=tau, hard=True)
        out = torch.zeros(x.shape[0], self.output_size).to("cuda")

        for i in range(self.n_decisions):
            out += self.gat(x, edge_index_dict[i]) * decisions[:, i:i + 1]

        return out

# the GNN encoder to encode graph information
class GNNEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, decision_size, decision_key):
        super().__init__()

        self.dh_layer_1 = DHGAT_Layer(input_size, hidden_size, decision_size, decision_key)
        self.dh_layer_2 = DHGAT_Layer(hidden_size, output_size, decision_size, decision_key)


    # x是（12836,305）edge(3)每一个里面是(2,xxxxxx)
    def forward(self, x, edge_index_dict):
        x = self.dh_layer_1(x, edge_index_dict).relu()
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.dh_layer_2(x, edge_index_dict).relu()
        return F.elu(x)


# the main module of each expert
class MyModel(nn.Module):
    def __init__(self, device, num_class, task, max_length=3840,
                 api_key="sk-xxx", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                 text_augmentation=None, graph_augmentation=None):
        super().__init__()

        # we employ deberta-v3 as the encode lm
        # from https://huggingface.co/microsoft/deberta-v3-large
        self.model = OpenAI(api_key=api_key, base_url=base_url)
        self.max_length = max_length

        self.graph_encoder = GNNEncoder(input_size=1024,
                                         hidden_size=512,
                                         output_size=1024,
                                         decision_size=2,
                                         decision_key=0)

        # specify the field of expert
        self.text_augmentation = text_augmentation
        self.graph_augmentation = graph_augmentation

        if text_augmentation is None:
            self.text_transfer = nn.Linear(1024, 1024)
        else:
            self.text_transfer = nn.Linear(1024 * 2, 1024)
        if graph_augmentation is None:
            self.graph_transfer = nn.Linear(1024, 1024)
        else:
            self.graph_transfer = nn.Linear(1024 * 2, 1024)

        self.cls = nn.Sequential(
            nn.Linear(1024 * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_class)
        )
        self.device = device
        self.pooling = global_mean_pool

        # cross entropy loss for binary classification
        if task == 'TASK1':
            self.loss_fn = nn.CrossEntropyLoss()
        # ZLPR loss for multi-label classification
        else:
            self.loss_fn = multilabel_categorical_cross_entropy

    import torch
    from openai import OpenAI

    def get_text_representation(self, text_list):
        """
        使用 OpenAI API 获取文本表示，并返回一个包含所有文本嵌入表示的列表。

        Args:
            text_list (list of str): 需要获取嵌入表示的文本列表。

        Returns:
            list of torch.Tensor: 包含所有文本嵌入表示的列表，每个嵌入表示是一个 PyTorch 张量。
        """
        reps = []  # 用于存储所有文本的嵌入表示
        client = OpenAI(
            api_key="sk-fea22c819b7b4be69fb3b821a7e804e6",  # 如果您没有配置环境变量，请在此处用您的API Key进行替换
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"  # 百炼服务的base_url
        )

        # 使用迭代器循环处理每个文本
        for text in text_list:
            response = client.embeddings.create(
                model="text-embedding-v3",
                input=[text],  # 每次处理一个文本
                dimensions=1024,
                encoding_format="float"
            )
            embedding_vector = response.data[0].embedding  # 获取嵌入向量
            tensor = torch.tensor(embedding_vector, dtype=torch.float32)  # 转换为 PyTorch 张量
            reps.append(tensor)  # 将张量添加到结果列表中
        reps=torch.stack(reps)
        return reps
    def forward(self, data):
        # text = data['text']
        # data['text_rep']= [torch.mean(tensor, dim=0) for tensor in data['text_rep']]
        # data['intent']= [torch.mean(tensor, dim=0) for tensor in data['intent']]
        text_reps =torch.stack(data['text_rep']).to("cuda")
        if self.text_augmentation is not None:
            text_augmentation_reps =torch.stack(data['intent']).to("cuda")
            text_reps = self.text_transfer(
                torch.cat([text_reps, text_augmentation_reps], dim=-1)
            )
        else:
            text_reps = self.text_transfer(text_reps)
        graphs = []
        for _, graph_info in enumerate(data['graph_info']):
            comment_reps =graph_info['comment_rep'].to("cuda")
            # comment_reps = self.lm(**comment_input).last_hidden_state.mean(dim=1)
            if self.graph_augmentation is not None:
                graph_augmentation = graph_info[self.graph_augmentation]
                graph_augmentation_reps = self.get_text_representation(graph_augmentation).to("cuda")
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
