import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from pathlib import Path
import argparse

import datasets
from datasets import Dataset

from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding, EarlyStoppingCallback, set_seed

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score

import json


# 1. Configuration
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        default="microsoft/deberta-v3-base",
    )
    return parser.parse_args()

args = parse_args()
MODEL_NAME = args.model_name
MODEL_TAG = MODEL_NAME.replace("/", "_")
SEED = 549
set_seed(SEED)

# Intent Classification Config
FOCAL_GAMMA = 1.8
BETA_CB = 0.999
TH_GRID = np.linspace(0.2, 0.8, 25)


# 2. Data Preparing
dataset = pd.read_csv(Path(__file__).resolve().parents[1] / "data/insurance_intent.csv")

# Train : Val : Test = 70 : 10 : 20
train_val_set, test_set = train_test_split(dataset, test_size=0.2, random_state=SEED, stratify=dataset["label"])

# Train Data
df_train_val = train_val_set.copy().reset_index(drop=True)
intent_label_encoder = LabelEncoder()
df_train_val["labels"] = intent_label_encoder.fit_transform(df_train_val["label"])
train_intent_df, eval_intent_df = train_test_split(df_train_val, test_size= 0.1 / 0.8, random_state=SEED, stratify=df_train_val["labels"])

# Test Data
test_df = test_set[["utterance"]].reset_index(drop=True)

# 3. Data Processing
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

def tok_fn(example):
    return tokenizer(example["utterance"], truncation=True, padding=False, max_length=512)

def build_ds(df, with_labels):
    if with_labels:
        ds = Dataset.from_pandas(df[["utterance", "labels"]])
        ds = ds.map(tok_fn, batched=True, desc="tokenize")

        keep_col = ["input_ids", "attention_mask", "token_type_ids", "labels"]
        drop_col = []
        for col in ds.column_names:
            if col not in keep_col:
                drop_col.append(col)
        ds = ds.remove_columns(drop_col)
        ds = ds.cast_column("labels", datasets.Value("int64"))

    else:
        ds = Dataset.from_pandas(df[["utterance"]])
        ds = ds.map(tok_fn, batched=True, desc="tokenize")

        keep_col = ["input_ids", "attention_mask", "token_type_ids"]
        drop_col = []
        for col in ds.column_names:
            if col not in keep_col:
                drop_col.append(col)
        ds = ds.remove_columns(drop_col)   

    return ds
    
train_intent_ds = build_ds(train_intent_df, True)
eval_intent_ds = build_ds(eval_intent_df, True)
test_ds = build_ds(test_df, False)


# 4. Metric Intent and Loss Function
def compute_metrics_err(p):
    y_true = p.label_ids
    y_pred = p.predictions.argmax(axis=1)
    acc = accuracy_score(y_true, y_pred)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    num_intent_labels = len(intent_label_encoder.classes_)
    _, _, f1_c, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0, labels=range(num_intent_labels))
    per_class = {}
    for i in range(num_intent_labels):
        per_class[f"f1/{intent_label_encoder.classes_[i]}"] = f1_c[i]
    return {"accuracy": acc, "precision_w": pr, "recall_w": rc, "f1_w": f1, **per_class}

def focal_loss(logits, labels, alpha, gamma=FOCAL_GAMMA):
    log_p = F.log_softmax(logits, dim=-1)
    alpha = torch.as_tensor(alpha, dtype=logits.dtype, device=logits.device)
    nll = torch.nn.NLLLoss(weight=alpha, reduction='none')
    ce = nll(log_p, labels)
    log_pt = log_p.gather(1, labels.view(-1, 1)).squeeze(1)
    pt = log_pt.exp()
    focal_term = (1 - pt).pow(gamma)

    loss = focal_term * ce
    return loss.mean()

class FocalCBTrainer(Trainer):
    def __init__(self, *args, cb_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.cb_weights = cb_weights
        
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        out = model(**inputs)
        loss = focal_loss(out.logits, labels, alpha=self.cb_weights, gamma=FOCAL_GAMMA)
        return (loss, out) if return_outputs else loss
    

# 5. Intent Classification Setup
common_args = dict(
    output_dir=f"./results/{MODEL_TAG}",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    greater_is_better=True, 
    learning_rate=1e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=6,
    warmup_ratio=0.1,
    label_smoothing_factor=0.0,
    weight_decay=0.01,
    logging_dir=f"./logs/{MODEL_TAG}",
    report_to="none",
    seed=SEED
)

num_intent_labels = len(intent_label_encoder.classes_)
model_intent = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=num_intent_labels, problem_type="single_label_classification")
args_intent = TrainingArguments(metric_for_best_model="f1_w", **common_args)

counts = np.bincount(train_intent_df["labels"].to_numpy(), minlength=num_intent_labels)
eff_num = 1.0 - np.power(BETA_CB, counts)
cb_w = (1.0 - BETA_CB) / np.maximum(eff_num, 1e-8)
cb_w = cb_w / cb_w.mean()
cb_w = np.clip(cb_w, 0.5, 3.0)
cb_weights = torch.tensor(cb_w, dtype=torch.float)

trainer_intent = FocalCBTrainer(
    model=model_intent,
    args=args_intent,
    train_dataset=train_intent_ds,
    eval_dataset=eval_intent_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics_err,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    cb_weights=cb_weights)

# 6. Model Training
trainer_intent.train()

# 7. Prediction
with torch.no_grad():
    pred_val_intent = trainer_intent.predict(eval_intent_ds)
    probs_val_intent = torch.tensor(pred_val_intent.predictions).softmax(dim=1).numpy()
    y_true_val_intent = pred_val_intent.label_ids
    best_th = np.full(num_intent_labels, 0.5, dtype=float)
    for k in range(num_intent_labels):
        yk = (y_true_val_intent == k).astype(int)
        f1s = []
        for t in TH_GRID:
            yhat_k = (probs_val_intent[:, k] >= t).astype(int)
            f1s.append(f1_score(yk, yhat_k, zero_division=0))
        best_th[k] = TH_GRID[int(np.argmax(f1s))]
    best_th = np.clip(best_th - 0.03, 0.1, 0.9)

with torch.no_grad():
    trainer_pred_intent = trainer_intent.predict(test_ds)
    intent_probs = torch.tensor(trainer_pred_intent.predictions).softmax(dim=1).numpy()
    adj = intent_probs - best_th[None, :]
    intent_ids = adj.argmax(axis=1)
    intent_types = intent_label_encoder.inverse_transform(intent_ids)
        
# 9. Storing
test_set_output = test_set.reset_index(drop=True)
test_set_output["predicted_intent"] = intent_types
test_set_output.to_csv(f"./results/{MODEL_TAG}/test_set_{MODEL_TAG}.csv", index=False)

artifact_dir = Path(f"./results/{MODEL_TAG}/final_model")
artifact_dir.mkdir(parents=True, exist_ok=True)

trainer_intent.save_model(str(artifact_dir))
tokenizer.save_pretrained(str(artifact_dir))

(artifact_dir / "intent_labels.json").write_text(
    json.dumps(intent_label_encoder.classes_.tolist(), indent=2),
    encoding="utf-8",
)

np.save(artifact_dir / "class_offsets.npy", best_th)