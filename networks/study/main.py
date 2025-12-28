import json
import os.path

from datasets import concatenate_datasets,load_dataset
from tokenizers.implementations import BertWordPieceTokenizer
from transformers import BertTokenizer, BertTokenizerFast

from proxy.utils import molde

bookcorpus=load_dataset("bookcorpus",split="train")
wiki = load_dataset("wikipedia","20230601.en",split="train")
wiki = wiki.remove_columns([col for col in wiki.column_names if col !="text"])
dataset = concatenate_datasets([bookcorpus,wiki])
d = dataset.train_test_split(test_size=0.1)

special_tokens = ["[PAD]","[UNK]","[CLS]","[SEP]","[MASK]","<S>","<T>"]
files=d["train"]
vocab_size=30522
max_length = 512
truncate_longer_samples = False
tokenizer = BertWordPieceTokenizer
tokenizer.train(files=files,vocab_size=vocab_size,special_tokens=special_tokens)
tokenizer.enable_truncation(max_length=max_length)
model_path="pretrained-bert"
if not os.path.isdir(model_path):
    os.mkdir(model_path)
tokenizer.save_model(model_path)
with open(os.path.join(model_path,"config.json"),"w") as f:
    tokenizer_cfg={
        "do_lower_case": True,
        "unk_token" : "[UNK]",
        "sep_token" : "[SEP]",
        "pad_token" : "[PAD]",
        "cls_token" : "[CLS]",
        "mask_token" : "[MASK]",
        "model_max_length" : max_length,
        "max_len" : max_length,
    }
    json.dump(tokenizer_cfg,f)
tokenizer = BertTokenizerFast.from_pretrained(model_path)

def encode_with_truncation(examples):
    return tokenizer(examples["test"],truncation=True,padding="max_length",max_length=max_length,return_spacial_tokens_mask=True)

def encode_without_truncation(examples):
    return tokenizer(examples["test"],return_spacial_tokens_mask=True)
encode =encode_with_truncation() if truncate_longer_samples else encode_without_truncation()
train_dataset=d["train"].map(encode,batched=True)
test_dataset=d["test"].map(encode,batched=True)

from itertools import chain
def group_texts(examples):
    concatenated_examples={k:list(chain(*examples[k])) for k in examples.keys()}
    total_length=len(concatenated_examples[list(examples.keys)[0]])
    if total_length>=max_length:
        total_length = (total_length // max_length)*max_length
