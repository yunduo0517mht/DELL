from datasets import  load_dataset
# from spacy.cli.benchmark_speed import warmup
from srsly.msgpack import epoch
from torch.utils.data import  DataLoader
from sentence_transformers import SentenceTransformer,losses,InputExample
# from torch_geometric import datasets

from ensemble.utils import molde

dataset= load_dataset("c-s-ale/alpaca-gpt4-zh",split="train")
dataset=dataset.train_test_split(test_size=0.3)
train_examples = []
for row in dataset["train"]:
    i = InputExample(texts=[row["instruction"]+row["input"],row["output"]])
    train_examples.append(i)
train_dataloader = DataLoader(train_examples,shuffle=True,batch_size=16)

model=SentenceTransformer('BAAI/bag-m3')
train_loss=losses.MultipleNegativesRankingLoss(model=model)
num_epochs=3
model.fit(train_objectives=[(train_dataloader,train_loss)],
          epochs=3,
          warmup_steps=0.1*len(train_dataloader)*num_epochs)
model.save_pretrained('output')

