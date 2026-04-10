import json
import logging
import os
import sys
import warnings
from dataclasses import dataclass, field
import numpy as np
from typing import List, Optional, Tuple, Union
import datasets
import evaluate
from datasets import load_dataset
import torch
from torch import nn
from torch.nn import CrossEntropyLoss
import transformers
from transformers import (
    PreTrainedModel,
    MODEL_FOR_MASKED_LM_MAPPING,
    AutoConfig,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    DataCollatorWithPadding,
)
from transformers.modeling_outputs import TokenClassifierOutput,SequenceClassifierOutput
from transformers.utils import send_example_telemetry
from transformers.utils.versions import require_version
from llm2vec import LLM2Vec
from sklearn.metrics import precision_score,recall_score,f1_score,accuracy_score,roc_auc_score
from entitylist_imm import entity_list
from torch.nn.utils.rnn import pad_sequence
from peft import LoraConfig, get_peft_model, PeftModel

from datasets import config
config.HF_DATASETS_CACHE = '/root/autodl-tmp/cache'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger = logging.getLogger(__name__)

class EntityTokenizer:
    def __init__(self):
        self.entity2id = {}
        self.id2entity = {}
        self.next_id = 0
    def fit(self, entity_list: List[str]):
        for entity in entity_list:
            if entity not in self.entity2id:
                self.entity2id[entity] = self.next_id
                self.id2entity[self.next_id] = entity
                self.next_id += 1
    def encode(self, entity: str) -> int:
        return self.entity2id.get(entity, -1)
    
    def decode(self, id: int) -> str:
        return self.id2entity.get(id, "UNK")
    
    def __len__(self):
        return len(self.entity2id)

    def save(self, path: str):
        save_dict = {
            'entity2id': self.entity2id,
            'id2entity': self.id2entity,
            'next_id': self.next_id
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(save_dict, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str):
        tokenizer = cls()
        with open(path, 'r', encoding='utf-8') as f:
            save_dict = json.load(f)
        tokenizer.entity2id = save_dict['entity2id']
        tokenizer.id2entity = {int(k): v for k, v in save_dict['id2entity'].items()}
        tokenizer.next_id = save_dict['next_id']
        return tokenizer

class MyModel(PreTrainedModel):
    def __init__(self, entity_vocab_size, config, model, pretrained_embeddings=None, saved_classifier=None, **model_args):
        PreTrainedModel.__init__(self, config)
        self.model = model
        self.entity_embeddings = nn.Embedding(
            entity_vocab_size, 
            config.hidden_size,
        ).to(model_args.get("torch_dtype"))
        if pretrained_embeddings is not None:
            print("Loaded embedding layer weights")
            self.entity_embeddings.weight.data.copy_(pretrained_embeddings.weight.data)
        else :
            print("Failed to load embedding layer weights, weights randomly initialized")

        self.entity_embeddings.weight.requires_grad = True
        self.time_embeddings = nn.Linear(10, config.hidden_size)

        if (
            hasattr(config, "classifier_dropout")
            and config.classifier_dropout is not None
        ):
            classifier_dropout = config.classifier_dropout
        elif hasattr(config, "hidden_dropout") and config.hidden_dropout is not None:
            classifier_dropout = config.hidden_dropout
        else:
            classifier_dropout = 0.1

        self.dropout = nn.Dropout(classifier_dropout)
        self.num_labels = config.num_labels
        self.post_init()
        seed = 1102
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        self.classifier = nn.Bilinear(
            config.hidden_size,
            config.hidden_size,
            config.num_labels
        ).to(model_args.get("torch_dtype"))

        if saved_classifier is not None:
            self.classifier.load_state_dict(saved_classifier.state_dict())
            self.classifier = self.classifier.to(model_args.get("torch_dtype"))
            print("Loaded classifier weights and biases")
        else:
            print("Failed to load classifier weights, performing random initialization")

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.LongTensor = None,
        special_attention_mask_1: torch.LongTensor = None,
        special_attention_mask_2: torch.LongTensor = None,
        timestamp: torch.FloatTensor = None,
        entity1_pos: torch.LongTensor = None,
        entity2_pos: torch.LongTensor = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
    ) -> Union[Tuple, SequenceClassifierOutput]:
        
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        input_ids_1 = input_ids * special_attention_mask_1
        input_ids_2 = input_ids * special_attention_mask_2
        embed_1 = self.entity_embeddings(input_ids_1)
        sam1 = special_attention_mask_1.unsqueeze(-1)
        embed_1 = sam1 * embed_1
        embed_2 = self.model.embed_tokens(input_ids_2)
        sam2 = special_attention_mask_2.unsqueeze(-1)
        embed_2 = sam2 * embed_2
        
        embed = embed_1 + embed_2

        outputs = self.model(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=embed,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        
        hidden_states = outputs[0]
        batch_size = hidden_states.size(0)
        batch_indices = torch.arange(batch_size).unsqueeze(-1)

        entity1_pos = entity1_pos.view(-1)
        entity1_pos = entity1_pos.unsqueeze(-1).unsqueeze(-1)
        entity1_pos = entity1_pos.expand(-1, 1, hidden_states.size(2))
        entity1_hidden = torch.gather(hidden_states, 1, entity1_pos)
        entity1_hidden = entity1_hidden.squeeze(1)
        entity2_pos = entity2_pos.view(-1)
        entity2_pos = entity2_pos.unsqueeze(-1).unsqueeze(-1)
        entity2_pos = entity2_pos.expand(-1, 1, hidden_states.size(2))
        entity2_hidden = torch.gather(hidden_states, 1, entity2_pos)
        entity2_hidden = entity2_hidden.squeeze(1)

        entity1_hidden = self.dropout(entity1_hidden)
        entity2_hidden = self.dropout(entity2_hidden)
        logits = self.classifier(entity1_hidden, entity2_hidden)
        loss = None
        if labels is not None:
            labels = labels.to(logits.device)
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
        )

@dataclass
class ModelArguments:
    model_name_or_path: str = field(
        metadata={"help": "Name or path of the pre-trained model"}
    )
    entity_embedding_path: str = field(
        default=None, metadata={"help": "Path to entity embedding layer weights"}
    )
    classifier_path: str = field(
        default=None, metadata={"help": "Checkpoint path"}
    )
    lora_addr: Optional[str] = field(
        default=None, metadata={"help": "LoRA checkpoint model address"}
    )
    torch_dtype: Optional[str] = field(
        default=None, metadata={"help": "Torch data type of the model"}
    )
    bidirectional: bool = field(
        default=True, metadata={"help": "Whether to use bidirectional attention"}
    )
    peft_addr: Optional[str] = field(
        default=None, metadata={"help": "PEFT model address"}
    )
    attn_implementation: Optional[str] = field(
        default="eager", metadata={ "help": "Attention implementation used in the model", "choices": ["eager", "sdpa", "flash_attention_2"]}
    )
    classifier_dropout: Optional[float] = field(
        default=0.1, metadata={"help": "Dropout rate of the model"}
    )
    model_class: str = field(
        default="custom", metadata={"help": "Optional 'custom' or 'auto'","choices": ["custom", "auto"]}
    )
    max_seq_length: int = field(
        default=128, metadata={"help": "Maximum sequence length"}
    )
    max_neighbor: int = field(
        default=128, metadata={"help": "Maximum neighbor node length"}
    )
    train_or_eval: Optional[str] = field(
        default="train", metadata={"help": "Train or evaluate the model"}
    )

@dataclass
class DataTrainingArguments:
    information: str = field(
        default="", metadata={"help": "Config related information"}
    )
    train_file: Optional[str] = field(
        default=None, metadata={"help": "Training data file path"}
    )
    validation_file: Optional[str] = field(
        default=None, metadata={"help": "Validation data file path"}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None, metadata={"help": "Number of worker processes for preprocessing"}
    )   
    num_labels: int = field(
        default=2, metadata={"help": "Number of label categories"}
    ) 

class WordTaskTrainer(Trainer):
    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving model checkpoint to {output_dir}")
        torch.save(self.model.classifier, os.path.join(output_dir, "classifier.pt"))
        self.model.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        entity_embeddings = self.model.entity_embeddings.weight.data
        torch.save(entity_embeddings, os.path.join(output_dir, "entity_embeddings.pt"))
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

from transformers import TrainerCallback, TrainingArguments, TrainerState, TrainerControl
class CustomSavingCallback(TrainerCallback):
    def __init__(self):
        self.latest_checkpoint = None
    def on_save(self, 
                args: TrainingArguments, 
                state: TrainerState, 
                control: TrainerControl, 
                model: nn.Module, 
                **kwargs):
        self.latest_checkpoint = os.path.join(
            args.output_dir, 
            f"checkpoint-{state.global_step}"
        )
        print(self.latest_checkpoint)
        if self.latest_checkpoint:
            print(f"Detected checkpoint saved to: {self.latest_checkpoint}")
            lora_save_path = os.path.join(self.latest_checkpoint, "lora")
            os.makedirs(lora_save_path, exist_ok=True)
            model.model.save_pretrained(lora_save_path)
        return control

class MyDataCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        
    def __call__(self, features):
        processed_features = []
        for f in features:
            all = \
            f["prompt_tokens"][0]+f["entity_ids_1"]+\
            f["prompt_tokens"][1]+f["input_ids_1"]+\
            f["prompt_tokens"][2]+f["neighbor_1"]+\
            f["prompt_tokens"][3]+f["entity_ids_2"]+\
            f["prompt_tokens"][4]+f["input_ids_2"]+\
            f["prompt_tokens"][5]+f["neighbor_2"]+\
            f["prompt_tokens"][6]+f["entity_ids_1"]+\
            f["prompt_tokens"][7]+f["entity_ids_2"]+\
            f["prompt_tokens"][8]

            attn = \
            f["prompt_mask"][0]+[1]+\
            f["prompt_mask"][1]+f["attention_mask_1"]+\
            f["prompt_mask"][2]+f["neighbor_mask_1"]+\
            f["prompt_mask"][3]+[1]+\
            f["prompt_mask"][4]+f["attention_mask_2"]+\
            f["prompt_mask"][5]+f["neighbor_mask_2"]+\
            f["prompt_mask"][6]+[1]+\
            f["prompt_mask"][7]+[1]+\
            f["prompt_mask"][8]

            attn1 = \
            [0]*len(f["prompt_mask"][0])+[1]+\
            [0]*len(f["prompt_mask"][1])+[0]*len(f["attention_mask_1"])+\
            [0]*len(f["prompt_mask"][2])+[1]*len(f["neighbor_mask_1"])+\
            [0]*len(f["prompt_mask"][3])+[1]+\
            [0]*len(f["prompt_mask"][4])+[0]*len(f["attention_mask_2"])+\
            [0]*len(f["prompt_mask"][5])+[1]*len(f["neighbor_mask_2"])+\
            [0]*len(f["prompt_mask"][6])+[1]+\
            [0]*len(f["prompt_mask"][7])+[1]+\
            [0]*len(f["prompt_mask"][8])

            attn2 = \
            f["prompt_mask"][0]+[0]+\
            f["prompt_mask"][1]+f["attention_mask_1"]+\
            f["prompt_mask"][2]+[0]*len(f["neighbor_mask_1"])+\
            f["prompt_mask"][3]+[0]+\
            f["prompt_mask"][4]+f["attention_mask_2"]+\
            f["prompt_mask"][5]+[0]*len(f["neighbor_mask_2"])+\
            f["prompt_mask"][6]+[0]+\
            f["prompt_mask"][7]+[0]+\
            f["prompt_mask"][8]

            entity1_pos = len(f["prompt_mask"][0])
            entity2_pos = len(f["prompt_mask"][0]+[0]+
            f["prompt_mask"][1]+f["attention_mask_1"]+
            f["prompt_mask"][2]+[0]*len(f["neighbor_mask_1"])+
            f["prompt_mask"][3])
            processed_features.append({
                "input_ids": all,
                "attention_mask": attn,
                "special_attention_mask_1": attn1,
                "special_attention_mask_2": attn2,
                "timestamp":f["timestamp"],
                "labels":f["labels"],
                "entity1_pos":entity1_pos,
                "entity2_pos":entity2_pos
            })
        return self._pad_features(processed_features)
        
    def _pad_features(self, features):
        max_length = max(len(f["input_ids"]) for f in features)
        pad_token_id = self.tokenizer.pad_token_id
        batch = {
            "input_ids": [],
            "attention_mask": [],
            "special_attention_mask_1": [],
            "special_attention_mask_2": [],
            "timestamp": [],
            "labels": [],
            "entity1_pos":[],
            "entity2_pos":[]
        }
        for f in features:
            pad_length = max_length - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [pad_token_id] * pad_length)
            batch["attention_mask"].append(f["attention_mask"] + [0] * pad_length)
            batch["special_attention_mask_1"].append(f["special_attention_mask_1"] + [0] * pad_length)
            batch["special_attention_mask_2"].append(f["special_attention_mask_2"] + [0] * pad_length)
            batch["timestamp"].append(f["timestamp"])
            batch["labels"].append(f["labels"])
            batch["entity1_pos"].append(f["entity1_pos"])
            batch["entity2_pos"].append(f["entity2_pos"])
        return {
            k: torch.tensor(v, dtype=torch.long)
            for k, v in batch.items()
        }

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1])
        )
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    entity_tokenizer = EntityTokenizer()
    entity_tokenizer.fit(entity_list)

    tokenizer_kwargs = {
        "add_prefix_space": True,
    }
    tokenizer = AutoTokenizer.from_pretrained(
            model_args.model_name_or_path, **tokenizer_kwargs
        )
    config_kwargs = {
        "num_labels": data_args.num_labels,
        "classifier_dropout": model_args.classifier_dropout,
    }

    config = AutoConfig.frompretrained(model_args.model_name_or_path, **config_kwargs)
    for k, v in config_kwargs.items():
        config.__setattr__(k, v)

    torch_dtype = (
        model_args.torch_dtype
        if model_args.torch_dtype in ["auto", None]
        else getattr(torch, model_args.torch_dtype)
    )
    
    pretrained_embeddings = None
    def load_entity_embeddings(file_path='entity_embeddings.pt'):
        weights = torch.load(file_path)
        num_entities, embedding_dim = weights.shape
        embedding_layer = torch.nn.Embedding(num_entities, embedding_dim)
        embedding_layer.weight.data.copy_(weights)
        return embedding_layer
    if os.path.exists(model_args.entity_embedding_path):
        pretrained_embeddings = load_entity_embeddings(model_args.entity_embedding_path)
    
    saved_classifier = None
    def load_classifier(classifier_path):
        if os.path.exists(classifier_path):
            saved_classifier = torch.load(classifier_path, weights_only=False)
            return saved_classifier
    saved_classifier = load_classifier(model_args.classifier_path)

    l2v = LLM2Vec.from_pretrained(
        base_model_name_or_path=model_args.model_name_or_path,
        enable_bidirectional=model_args.bidirectional,
        peft_model_name_or_path=model_args.peft_addr,
        merge_peft=True,
        torch_dtype=torch_dtype,
        attn_implementation=model_args.attn_implementation,
        device_map=device
    )

    model = MyModel(
        model=l2v.model,
        config=config,
        torch_dtype=torch_dtype,
        entity_vocab_size=len(entity_tokenizer),
        pretrained_embeddings=pretrained_embeddings,
        saved_classifier=saved_classifier
    )
    def initialize_peft(
        model,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_modules: Optional[List[str]] = None,
    ):
        if lora_modules is None and model.config.__class__.__name__ in [
            "LlamaConfig",
            "MistralConfig",
            "GemmaConfig",
            "Qwen2Config",
        ]:
            lora_modules = [
                "q_proj",
                "v_proj",
                "k_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ]
        elif lora_modules is None:
            raise ValueError("lora_modules must be specified for this model.")

        config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=lora_modules,
            lora_dropout=lora_dropout,
            bias="none",
            task_type=None,
        )

        if(model_args.lora_addr is not None):
            is_train = (model_args.train_or_eval == 'train')
            model = PeftModel.from_pretrained(model, model_args.lora_addr, is_trainable=is_train)
            print(f"LoRA adapter loaded successfully, is_trainable={is_train}.")
            print(f"Model's Lora trainable parameters:")
            if is_train:
                model.print_trainable_parameters()
            return model
        else:
            model = get_peft_model(model, config)
            print("No LoRA address specified, re-initializing LoRA")
            print(f"Model's Lora trainable parameters:")
            model.print_trainable_parameters()
            return model

    model.model = initialize_peft(
        model.model,
    )

    print("\n===== Checking parameter freeze status =====")
    for name, param in model.named_parameters():
        if param.requires_grad:
            pass
        else:
            pass

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params}, Trainable parameters: {trainable_params} ({trainable_params/total_params*100:.2f}%)")
    
    MyTrainer = WordTaskTrainer
    pass

    data_files={}
    data_files["train"] = data_args.train_file
    data_files["validation"] = data_args.validation_file
    dataset = load_dataset('json', data_files=data_files)

    prompt = ["Background Information: The description of [",
        "] is as follows: [",
        "], and its related entities include [",
        "]; The description of [",
        "] is as follows: [",
        "], and its related entities include [",
        "]. Question: Please directly predict whether any relationship or connection will form between [",
        "] and [",
        "] in the future? Answer yes or no."
        ]
    prompt_list = tokenizer(prompt,padding=False)

    def tokenize_and_align_labels(examples):
        padding = False  
        max_seq_length = model_args.max_seq_length  
        def filter_lists(list1, list2, max_length):
            import random
            if(max_length == False):
                return list1,list2
            else:
                needed1 = min(len(list1), max_length)
                needed2 = min(len(list2), max_length)
                result1 = list1[:needed1]
                result2 = list2[:needed2]
                return result1, result2
        max_neighbor = model_args.max_neighbor
        neighbor_text_1 ,neighbor_text_2 = filter_lists(examples["neighbors1"],examples["neighbors2"],max_neighbor)

        entity1_description_tokens = tokenizer(
            examples["entity1_description"], 
            truncation=True, 
            padding=padding, 
            max_length=max_seq_length, 
        )
        entity2_description_tokens = tokenizer(
            examples["entity2_description"], 
            truncation=True, 
            padding=padding, 
            max_length=max_seq_length, 
        )
        entity1_id_tokens = entity_tokenizer.encode(examples["entity1_id"])
        entity2_id_tokens = entity_tokenizer.encode(examples["entity2_id"])
        neighbor_1 = [entity_tokenizer.encode(exp) for exp in neighbor_text_1]
        neighbor_mask_1 = [1] * len(neighbor_1)
        neighbor_2 = [entity_tokenizer.encode(exp) for exp in neighbor_text_2]
        neighbor_mask_2 = [1] * len(neighbor_2)
        labels = examples["label"]
        times = examples["time"]
        tokenized_inputs = {
            "prompt_tokens":prompt_list["input_ids"],
            "prompt_mask":prompt_list["attention_mask"],
            "input_ids_1": entity1_description_tokens["input_ids"],
            "attention_mask_1": entity1_description_tokens["attention_mask"],
            "entity_ids_1": [entity1_id_tokens],
            "neighbor_1":neighbor_1,
            "neighbor_mask_1":neighbor_mask_1,
            "input_ids_2": entity2_description_tokens["input_ids"],
            "attention_mask_2": entity2_description_tokens["attention_mask"],
            "entity_ids_2": [entity2_id_tokens],
            "neighbor_2":neighbor_2,
            "neighbor_mask_2":neighbor_mask_2,
            "timestamp": times,
            "labels": labels
        }
        return tokenized_inputs
    from datasets import Features, Sequence, Value

    custom_features = Features({
        "prompt_tokens": Sequence(Sequence(Value("int64"))),
        "prompt_mask": Sequence(Sequence(Value("int64"))),
        "input_ids_1": Sequence(Value("int64")),
        "attention_mask_1": Sequence(Value("int64")),
        "entity_ids_1": Sequence(Value("int64")),
        "neighbor_1": Sequence(Value("int64")),
        "neighbor_mask_1": Sequence(Value("int64")),
        "input_ids_2": Sequence(Value("int64")),
        "attention_mask_2": Sequence(Value("int64")),
        "entity_ids_2": Sequence(Value("int64")),
        "neighbor_2": Sequence(Value("int64")),
        "neighbor_mask_2": Sequence(Value("int64")),
        "timestamp": Value("int64"),
        "labels": Value("int64")
    })
    tokenized_dataset = dataset.map(
        tokenize_and_align_labels,
        batched=False,
        remove_columns=["entity1_description", "entity2_description", "entity1_id", "entity2_id", "label", "time","neighbors1","neighbors2"],  
        load_from_cache_file=True,  
        features=custom_features, 
        num_proc=16,
    )
    data_collator = MyDataCollator(tokenizer=tokenizer)

    def compute_metrics(p):
        predictions, labels = p
        pos_scores = predictions[:, 1] 
        predictions = np.argmax(predictions, axis=1)  
        if len(labels.shape) > 1:
            labels = labels.flatten()
        return {
            "accuracy": accuracy_score(labels, predictions),
            "precision": precision_score(labels, predictions),
            "recall": recall_score(labels, predictions),
            "f1": f1_score(labels, predictions),
            "micro_f1": f1_score(labels, predictions,average="micro"),
            "macro_f1": f1_score(labels, predictions,average="macro")
        }
    
    model.to(device)
    print(f"Model is now on device: {next(model.parameters()).device}")

    custom_saver_callback = CustomSavingCallback()
    trainer = MyTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[custom_saver_callback],
    )
    if(model_args.train_or_eval=='train'):
        trainer.train()
    
    if(model_args.train_or_eval=='eval'):
        final_eval_results = trainer.evaluate()
        print("=== Final evaluation results ===")
        print(final_eval_results)
        trainer.save_state()

if __name__ == "__main__":
    main()