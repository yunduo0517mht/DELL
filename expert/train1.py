import json
from dataset import NewsDataset, my_collate_fn, MySampler
from expert.DHGATmodel import MyModel
from torch.utils.data import DataLoader
import torch
import os
from tqdm import tqdm
from sklearn.metrics import f1_score

CUDA_LAUNCH_BLOCKING=1
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# parser = ArgumentParser()
# parser.add_argument('--task', type=str)
# parser.add_argument('--dataset_name', type=str)
# parser.add_argument('--batch_size', type=int, default='4')
# parser.add_argument('--text_augmentation', type=str)
# parser.add_argument('--graph_augmentation', type=str)
# parser.add_argument('--lr', type=float, default=1e-4)
# args = parser.parse_args()


task = 'TASK1'
dataset_name = "Pheme"
text_augmentation =None
graph_augmentation=None
batch_size=8

# task = args.task
# dataset_name = args.dataset_name
# batch_size = args.batch_size
# text_augmentation = args.text_augmentation
# graph_augmentation = args.graph_augmentation
# lr = args.lr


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


def train(train_loader, val_loader, test_loader, name):
    if not os.path.exists('4.11（86）checkpoints'):
        os.mkdir('4.11（86）checkpoints')
    save_path = '4.11（86）checkpoints/{}'.format(name)
    if not os.path.exists(save_path):
        os.mkdir(save_path)
    model = MyModel(device=device,num_class=train_loader.dataset.num_class, task=task,
                    api_key="sk-fea22c819b7b4be69fb3b821a7e804e6", base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                    text_augmentation=text_augmentation,
                    graph_augmentation=graph_augmentation).to(device)
    #优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

    best_acc = 0
    best_state = model.state_dict()
    for key, value in best_state.items():
        best_state[key] = value.clone()
    no_up = 0

    #这段代码的意思是：1. **循环训练**：进行最多100个训练周期。并获取训练损失和训练准确率。
    #3. **验证模型**
    #4. **更新最佳准确率**
    #5. **没有提升次数跟踪**：如果当前准确率没有提升，并且已经训练超过8个周期，记录没有提升的次数。
    #6. **提前终止训练**：如果连续16个周期没有提升，停止训练。#7. **打印结果**
    for _ in range(100):
        train_loss, train_acc = train_one_epoch(model, optimizer, train_loader, _)
        acc = validation(model, val_loader, _)
        if acc > best_acc:
            best_acc = acc
            no_up = 0
            for key, value in model.state_dict().items():
                best_state[key] = value.clone()
        else:
            if _ >= 8:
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
