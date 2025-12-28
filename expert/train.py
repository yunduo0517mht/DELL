import json
from dataset import NewsDataset, my_collate_fn, MySampler
from expert.DHGATmodel import MyModel
from torch.utils.data import DataLoader
import torch
import os
from tqdm import tqdm
from sklearn.metrics import f1_score

import numpy as np
CUDA_LAUNCH_BLOCKING=1
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


task = 'TASK1'
dataset_name = "Pheme"
text_augmentation =None
# text_augmentation =None
graph_augmentation=None
batch_size=8

def get_metric(y_true, y_pred):
    return f1_score(y_true, y_pred, average='macro') * 100


def train_one_epoch(model, optimizer, loader, epoch):
    model.train()
    ave_loss = 0
    cnt = 0
    all_truth = []
    all_preds = []
    pbar = tqdm(loader, desc='train {} epoch'.format(epoch), leave=False)
    for batch in pbar:
        optimizer.zero_grad()
        out, loss = model(batch)
        if task == 'TASK1':
            preds = out.argmax(-1).to('cpu')
        else:
            preds = (out > 0).to(torch.long).to('cpu')
        truth =batch['label'] .to('cpu')
        #获取损失函数的梯度。
        loss.backward()
        optimizer.step()
        ave_loss += loss.item() * len(batch)
        cnt += len(batch)
        all_truth.append(truth)
        all_preds.append(preds)
    ave_loss /= cnt
    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_truth = torch.cat(all_truth, dim=0).numpy()
    return ave_loss, get_metric(all_truth, all_preds)

@torch.no_grad()
def validation(model, loader, epoch):
    model.eval()
    all_truth = []
    all_preds = []
    pbar = tqdm(loader, desc='valuate {} epoch'.format(epoch), leave=False)
    for batch in pbar:
        out,_ = model(batch)
        if task == 'TASK1':
            preds = out.argmax(-1).to('cpu')
        else:
            preds = (out > 0).to(torch.long).to('cpu')
        truth =batch['label'] .to('cpu')
        all_truth.append(truth)
        all_preds.append(preds)
    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_truth = torch.cat(all_truth, dim=0).numpy()
    return get_metric(all_truth, all_preds)


def train(train_loader, val_loader, test_loader, name, resume_from=None):
    if not os.path.exists('checkpoints'):
        os.mkdir('checkpoints')
    save_path = 'checkpoints/{}'.format(name)
    if not os.path.exists(save_path):
        os.mkdir(save_path)

    model = MyModel(device=device, num_class=train_loader.dataset.num_class, task=task,
                    api_key="sk-fea22c819b7b4be69fb3b821a7e804e6",
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    text_augmentation=text_augmentation,
                    graph_augmentation=graph_augmentation).to(device)

    # Load the model state if resuming training
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    best_acc = 0
    best_state = model.state_dict()
    for key,value in best_state.items():
        best_state[key] = value.clone()
    no_up = 0
    for epoch in range(100):
        train_loss, train_acc = train_one_epoch(model, optimizer, train_loader, epoch)
        acc = validation(model, val_loader, epoch)

        if acc > best_acc:
            best_acc = acc
            no_up = 0
            for key, value in model.state_dict().items():
                best_state[key] = value.clone()
        else:
            if epoch >= 8:
                no_up += 1
        if no_up >= 16:
            break
        print('train loss: {:.2f}, train metric: {:.2f}, now best val metric: {:.2f}'.
                  format(train_loss, train_acc, best_acc))
    model.load_state_dict(best_state)
    acc = validation(model, test_loader, 0)
    print('train {} done. val metric: {:.2f}, test metric: {:.2f}'.format(name, best_acc, acc))
    cnt = 0
    while True:
        checkpoint_path = '{}/{:.2f}_{}.pt'.format(save_path, acc, cnt)
        if not os.path.exists(checkpoint_path):
            break
        cnt += 1
    torch.save(best_state, checkpoint_path)

def main():
    #自定义了dataset和采样器,dataset里就已经有了所需要的完整信息了
    dataset = NewsDataset(task, dataset_name)
    train_indices = json.load(open(f'../data/split/{task}_{dataset_name}/train.json', encoding='utf-8'))
    val_indices = json.load(open(f'../data/split/{task}_{dataset_name}/val.json', encoding='utf-8'))
    test_indices = json.load(open(f'../data/split/{task}_{dataset_name}/test.json', encoding='utf-8'))

    train_sampler = MySampler(train_indices, shuffle=True)
    val_sampler = MySampler(val_indices, shuffle=False)
    test_sampler = MySampler(test_indices, shuffle=False)
    train_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=my_collate_fn, sampler=train_sampler)
    val_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=my_collate_fn, sampler=val_sampler)
    test_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=my_collate_fn, sampler=test_sampler)
    train_name = '{}_{}_{}_{}'.format(task, dataset_name, text_augmentation, graph_augmentation)
    for _ in range(5):
        train(train_loader, val_loader, test_loader, train_name)


if __name__ == '__main__':
    main()
