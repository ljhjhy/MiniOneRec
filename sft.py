import npu_support
import os
import sys
from typing import List
import numpy as np 
import fire
import torch
import transformers
from datasets import load_dataset, concatenate_datasets
from transformers import EarlyStoppingCallback, AutoConfig
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union
from dataclasses import dataclass
import torch.nn as nn
import math
import warnings
from functools import partial
import numpy as np 
import fire
import transformers
from torch.optim.lr_scheduler import LambdaLR
import json
import torch.nn as nn
# 原版训练仍可使用 AutoModelForCausalLM；开启历史适配器时使用下面的 Qwen2 子类。
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2ForCausalLM
# 让自定义 Qwen 的输出格式保持与 Transformers 标准因果语言模型一致。
from transformers.modeling_outputs import CausalLMOutputWithPast
from data import D3Dataset, SFTData, SidSFTDataset, SidItemFeatDataset, FusionSeqRecDataset, PreferenceSFTDataset, UserPreference2sidSFTDataset, TitleHistory2SidSFTDataset
import random
from datasets import Dataset as HFDataset
from torch.utils.data import ConcatDataset


class HistoryAdapter(nn.Module):
    """
    历史感知门控残差适配器。

    原版 Qwen 把用户历史当作一长段文本处理；这里额外把每个历史商品看成一个独立单元，
    根据当前预测位置选择更相关的商品，再把该信息以残差的方式加回 Qwen 隐藏状态。
    它位于 Qwen 主体之后、lm_head 之前；并不直接改动 Qwen 内部自注意力层。
    """

    def __init__(self, hidden_size, rank=32):
        super().__init__()
        if rank <= 0:
            raise ValueError("history_rank must be positive")
        self.rank = rank

        # hidden_size 是 Qwen 隐藏向量长度；rank 是较小的中间维度，例如 32。
        # 先降到较小空间做注意力，可以减少新增参数和显存开销。
        self.query = nn.Linear(hidden_size, rank, bias=False)
        self.key = nn.Linear(hidden_size, rank, bias=False)
        self.value = nn.Linear(hidden_size, rank, bias=False)

        # gate 决定当前预测位置要注入多少历史信息，取值在 0 到 1 之间。
        self.gate = nn.Linear(2 * rank, 1)
        self.out = nn.Linear(rank, hidden_size, bias=False)

        # 输出层全零初始化：刚开始训练时 residual 恒为零，改进模型的输出与原版 Qwen 一致；
        # 随训练进行，梯度会让它逐渐学习应加入多少历史信息。
        nn.init.zeros_(self.out.weight)

    def forward(self, hidden_states, history_states, history_mask, query_mask):
        # hidden_states: [batch, 序列长度, hidden_size]，来自 Qwen 主体。
        # history_states: [batch, 历史商品数, hidden_size]，每个商品一个向量。
        # history_mask 排除为了凑齐 batch 而补的空商品；query_mask 限定哪些位置可以使用历史。
        history_states = history_states.masked_fill(~history_mask.unsqueeze(-1), 0)

        # 当前 token 的隐藏状态形成 Query；每个历史商品形成 Key 和 Value。
        # 因而不同用户、不同生成位置可以关注不同的历史商品。
        q = self.query(hidden_states)
        k = self.key(history_states)
        v = self.value(history_states)

        # Query 与每个历史 Key 的点积是相关性分数；softmax 后得到历史商品的重要性权重。
        # 用 float32 计算分数可提升 BF16/FP16 训练时的数值稳定性。
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.rank)
        scores = scores.masked_fill(~history_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1) * history_mask.unsqueeze(1)
        context = torch.matmul(weights.to(v.dtype), v)

        # 门控让模型自行决定“当前一步是否需要历史”，而不是强制所有历史都同样影响预测。
        gate = torch.sigmoid(self.gate(torch.cat((q, context), dim=-1)))
        residual = self.out(gate * context).to(hidden_states.dtype)
        active = query_mask & history_mask.any(dim=-1, keepdim=True)

        # SID↔标题任务没有用户历史：它仍使用统一的数据格式，但 residual 为 0，不改变 Qwen。
        return hidden_states + residual.masked_fill(~active.unsqueeze(-1), 0)


class HistoryQwen2ForCausalLM(Qwen2ForCausalLM):
    """在 Qwen2/Qwen2.5 上挂接 HistoryAdapter 的模型类。"""

    def __init__(self, config):
        # 配置会随 checkpoint 一起保存，使 evaluate.py 能识别这是一个带历史模块的模型。
        config.history_adapter_enabled = True
        config.history_rank = getattr(config, "history_rank", 32)
        super().__init__(config)
        self.history_adapter = HistoryAdapter(config.hidden_size, config.history_rank)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HistoryAdapter):
            # 从“原始 Qwen”加载时，Transformers 会初始化新增模块；这里再次保证输出层为零，
            # 使改进模型在训练开始时严格退化为原版模型。
            nn.init.zeros_(module.out.weight)

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None,
        cache_position=None, logits_to_keep=0, history_item_ids=None,
        history_token_mask=None, history_response_start=None, return_dict=None,
        **kwargs,
    ):
        # 开启历史适配器后，必须由 HistoryDataCollator 传入这三项额外数据。
        if any(x is None for x in (history_item_ids, history_token_mask, history_response_start)):
            raise ValueError("History model requires history tensors; use HistoryDataCollator")

        # 生成时 KV cache 中已有过去 token；先读取长度，后面才能知道当前 token 的真实位置。
        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0

        # self.model 是原始 Qwen Transformer 主体。它先像原版一样处理整段文本，
        # 得到每个位置的隐藏状态；历史适配器将在其后加入额外信息。
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=use_cache, cache_position=cache_position, return_dict=True, **kwargs,
        )
        hidden = outputs.last_hidden_state

        # data.py 提供每个历史 SID 的 token 编号。这里查 Qwen 输入词嵌入，并对同一 SID 的
        # 多个 token 取平均，得到“每个历史商品一个向量”。这不是完整的历史 token 隐藏状态，
        # 而是轻量的商品表示，便于低成本计算商品级注意力。
        embedding = self.get_input_embeddings()
        item_ids = history_item_ids.to(embedding.weight.device)
        token_mask = history_token_mask.to(embedding.weight.device, dtype=torch.bool)
        item_states = embedding(item_ids).masked_fill(~token_mask.unsqueeze(-1), 0)
        item_states = item_states.sum(dim=-2) / token_mask.sum(dim=-1, keepdim=True).clamp_min(1)
        item_states = item_states.to(device=hidden.device, dtype=hidden.dtype)
        item_mask = token_mask.any(dim=-1).to(hidden.device)

        # 最后一个 prompt token 负责预测第一个答案 token；之后新生成的 token 也应持续使用历史。
        # 因此只从 history_response_start 起启用历史适配器，避免修改普通提示词位置的隐藏状态。
        if cache_position is None:
            positions = torch.arange(past_length, past_length + hidden.shape[1], device=hidden.device)
        else:
            positions = cache_position.to(hidden.device)
        query_mask = positions.unsqueeze(0) >= history_response_start.to(hidden.device).unsqueeze(1)
        hidden = self.history_adapter(hidden, item_states, item_mask, query_mask)

        # lm_head 把隐藏状态转换为词表中每个 token 的分数；后续 loss、generate 等接口
        # 仍遵循 Transformers 的标准格式，因此 Trainer 和推理代码可以继续使用。
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden[:, indices, :])
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        result = CausalLMOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states, attentions=outputs.attentions,
        )
        if return_dict is False or (return_dict is None and not self.config.use_return_dict):
            return result.to_tuple()
        return result


def load_sft_model(base_model, history_adapter=None, history_rank=32, train_from_scratch=False, **kwargs):
    """训练和评测共用的模型加载器，负责区分基线 checkpoint 与改进 checkpoint。"""
    config = AutoConfig.from_pretrained(base_model)

    # 历史模块是否已随 checkpoint 保存；这是恢复改进模型时最可靠的标记。
    saved_history = getattr(config, "history_adapter_enabled", False)
    if saved_history and history_adapter is False:
        raise ValueError("This checkpoint contains a history adapter; do not load it as a baseline")
    enabled = saved_history if history_adapter is None else history_adapter
    if enabled:
        # 当前实现继承 Qwen2ForCausalLM，因此只支持 Qwen2/Qwen2.5 架构。
        if config.model_type != "qwen2":
            raise ValueError("History adapter currently supports Qwen2/Qwen2.5 only")
        config.history_adapter_enabled = True
        if not saved_history:
            config.history_rank = history_rank
        model_class = HistoryQwen2ForCausalLM
    else:
        model_class = AutoModelForCausalLM
    if train_from_scratch:
        if model_class is AutoModelForCausalLM:
            return model_class.from_config(config)
        return model_class(config)
    if saved_history:
        # 加载已训练的改进 checkpoint 时，额外检查 history_adapter 权重是否完整，
        # 防止错误地用一个不完整 checkpoint 做评测。
        model, loading_info = model_class.from_pretrained(
            base_model, config=config, output_loading_info=True, **kwargs,
        )
        if any(key.startswith("history_adapter.") for key in loading_info["missing_keys"]):
            raise ValueError("Checkpoint is missing trained history-adapter weights")
        return model
    if enabled:
        # 固定随机数状态，使之后新增 SID token 的随机初始化与基线可比较。
        with torch.random.fork_rng(devices=[]):
            return model_class.from_pretrained(base_model, config=config, **kwargs)
    return model_class.from_pretrained(base_model, config=config, **kwargs)


class HistoryDataCollator:
    """把不同长度文本和不同数量的历史商品补齐为一个 batch。"""

    def __init__(self, tokenizer, pad_to_multiple_of=8):
        self.tokenizer = tokenizer
        self.text_collator = transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=pad_to_multiple_of, return_tensors="pt", padding=True,
        )

    def __call__(self, features):
        text_features, histories, starts, lengths = [], [], [], []
        for feature in features:
            feature = dict(feature)

            # 普通 DataCollator 只能处理一维 token 序列；先取出可变长度的嵌套历史数据，
            # 再由下面的代码单独补齐。
            histories.append(feature.pop("history_item_ids"))
            starts.append(feature.pop("history_response_start"))
            lengths.append(len(feature["input_ids"]))
            text_features.append(feature)
        batch = self.text_collator(text_features)
        batch = {key: value for key, value in batch.items() if value is not None}
        batch_size, width = batch["input_ids"].shape

        # 一个 batch 内用户的历史商品数、每个 SID 的 token 数可能不同；补到当前 batch 的最大值。
        # token_mask 会标明真实 token，补齐位置不会参与历史注意力计算。
        max_items = max(1, max(map(len, histories)))
        max_tokens = max(1, max((len(item) for history in histories for item in history), default=0))
        item_ids = torch.full((batch_size, max_items, max_tokens), self.tokenizer.pad_token_id, dtype=torch.long)
        token_mask = torch.zeros_like(item_ids, dtype=torch.bool)
        for row, history in enumerate(histories):
            for col, tokens in enumerate(history):
                item_ids[row, col, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
                token_mask[row, col, :len(tokens)] = True
        batch["history_item_ids"] = item_ids
        batch["history_token_mask"] = token_mask

        # 项目使用左侧 padding：短样本会在左边多出 pad token，因此答案起点也要右移相同距离。
        batch["history_response_start"] = torch.tensor([
            start + (width - length if self.tokenizer.padding_side == "left" else 0)
            for start, length in zip(starts, lengths)
        ], dtype=torch.long)
        return batch


class TokenExtender:
    def __init__(self, data_path, dataset, index_file=".index.json"):
        self.data_path = data_path
        self.dataset = dataset
        self.index_file = index_file
        self.indices = None
        self.new_tokens = None
        
    def _load_data(self):
        with open(os.path.join(self.data_path, self.dataset + self.index_file), 'r') as f:
            self.indices = json.load(f)
    
    def get_new_tokens(self):
        if self.new_tokens is not None:
            return self.new_tokens
            
        if self.indices is None:
            self._load_data()
        
        self.new_tokens = set()
        for index in self.indices.values():
            for token in index:
                self.new_tokens.add(token)
        self.new_tokens = sorted(list(self.new_tokens))
        
        return self.new_tokens


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _get_cosine_schedule_with_warmup_lr_lambda(
    current_step, *, num_warmup_steps, num_training_steps, num_cycles
):
    if current_step < num_warmup_steps:
        return max(0.1, float(current_step) / float(max(1, num_warmup_steps)))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return max(0.1, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

def get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps, num_training_steps, num_cycles: float = 0.5, last_epoch: int = -1
):

    lr_lambda = partial(
        _get_cosine_schedule_with_warmup_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        num_cycles=num_cycles,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)



def train(
    # model/data params
    base_model: str = "",  # the only required argument
    train_file: str="",
    eval_file: str="",
    output_dir: str = "",
    sample: int = -1,
    seed: int = 42,
    
    # training hyperparams
    batch_size: int = 128,
    micro_batch_size: int = 4,
    num_epochs: int = 10,
    learning_rate: float = 3e-4,
    cutoff_len: int = 512,
    # llm hyperparams
    group_by_length: bool = False,  # faster, but produces an odd training loss curve
    freeze_LLM: bool = False,  # freeze LLM parameters, only train new token embeddings
    # wandb params
    wandb_project: str = "",
    wandb_run_name: str = "",
    resume_from_checkpoint: str = None,  # either training checkpoint or final adapter
    category: str="",
    train_from_scratch: bool = False,
    sid_index_path: str = "",
    item_meta_path: str = "",
    # False：完全使用原版 MiniOneRec；True：加载带 HistoryAdapter 的 Qwen 子类。
    history_adapter: bool = False,
    # 历史注意力的低秩维度；值越大参数越多、表达能力也更强。
    history_rank: int = 32,
    # 日志平台。sft.sh 默认传 none，避免训练时要求登录 WandB。
    report_to: str = "none",
):
    set_seed(seed)
    os.environ['WANDB_PROJECT'] = wandb_project
    category_dict = {"Industrial_and_Scientific": "industrial and scientific items", "Office_Products": "office products", "Toys_and_Games": "toys and games", "Sports": "sports and outdoors", "Books": "books"}
    print(category)
    category = category_dict[category]
    assert (
        base_model
    ), "Please specify a --base_model, e.g. --base_model='decapoda-research/llama-7b-hf'"
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # 有效全局 batch = 每卡 micro_batch_size × GPU 进程数 × 梯度累积步数。
    # 这里先检查它能整除，避免配置错误导致不同 GPU 的训练量不一致。
    if world_size <= 0 or micro_batch_size <= 0 or batch_size <= 0 or batch_size % (micro_batch_size * world_size):
        raise ValueError("batch_size must be divisible by micro_batch_size * GPU process count")
    gradient_accumulation_steps = batch_size // micro_batch_size
    device_map = "auto"
    ddp = world_size != 1
    if ddp:
        device_map = {"": int(os.environ.get("LOCAL_RANK") or 0)}
        gradient_accumulation_steps = gradient_accumulation_steps // world_size

    # 统一通过加载器选择“原版 Qwen”或“带历史模块的 Qwen”，训练和评测使用同一规则。
    model = load_sft_model(
        base_model, history_adapter=history_adapter, history_rank=history_rank,
        train_from_scratch=train_from_scratch, torch_dtype=torch.bfloat16,
    )
    if train_from_scratch:
        print("Training from scratch!")
        
    tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    original_vocab_size = len(tokenizer)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    
    # 即使索引文件不存在或没有新增 SID，也先定义为空列表，避免后面的冻结逻辑引用未定义变量。
    new_tokens = []
    if sid_index_path and os.path.exists(sid_index_path):
        print(f"Loading index from {sid_index_path}")
        token_extender = TokenExtender(
            data_path=os.path.dirname(sid_index_path),
            dataset=os.path.basename(sid_index_path).split('.')[0]
        )
        new_tokens = token_extender.get_new_tokens()
        if new_tokens:
            print(f"Adding {len(new_tokens)} new tokens to tokenizer")
            tokenizer.add_tokens(new_tokens)
            model.resize_token_embeddings(len(tokenizer))

    # Freeze LLM parameters if required
    if freeze_LLM:
        print("Freezing LLM parameters, only training new token embeddings")
        for param in model.parameters():
            param.requires_grad = False

        if sid_index_path and os.path.exists(sid_index_path) and new_tokens:
            embedding_layer = model.get_input_embeddings()
            if embedding_layer.weight.shape[0] > original_vocab_size:
                embedding_layer.weight.requires_grad = True

                def mask_grad(grad):
                    # grad shape: [vocab_size, hidden_dim]
                    grad[:original_vocab_size].zero_()
                    return grad
                
                embedding_layer.weight.register_hook(mask_grad)

                print(f"Unfrozen {len(new_tokens)} new token embeddings "
                    f"(indices {original_vocab_size} to {len(tokenizer)-1})")

        else:
            print("Warning: freeze_LLM=True but no new tokens added. All parameters are frozen!")

        # Print the number of trainable parameters (it will still report the size of the entire embedding matrix, but only the newly added rows will have non-zero gradients).
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params     = sum(p.numel() for p in model.parameters())
        print(f"Trainable parameters (with grad-mask): {trainable_params:,} / "
            f"{total_params:,} ({100*trainable_params/total_params:.2f}%)")
        
    if history_adapter:
        # 若用户选择 freeze_LLM=True，这里仍让新增历史模块保持可训练；当前 sft.sh 默认
        # freeze_LLM=False，所以实际训练的是 Qwen 全部参数加上历史模块。
        for parameter in model.history_adapter.parameters():
            parameter.requires_grad = True

    train_datasets = []
    # train_data1 = SFTData(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len,  sample=sample, seed=seed, category=category)
    # 三类训练任务都接收同一开关：主任务和历史→标题任务有真实历史；SID↔标题任务没有历史，
    # 会得到空历史并保持原版输出。
    train_data1 = SidSFTDataset(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, history_adapter=history_adapter)
    train_datasets.append(train_data1)
    train_data2 = SidItemFeatDataset(item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, history_adapter=history_adapter)
    train_datasets.append(train_data2)
    train_data3 = FusionSeqRecDataset(train_file=train_file, item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, history_adapter=history_adapter)
    train_datasets.append(train_data3)
    # train_data4 = SFTData(train_file=train_file, tokenizer=tokenizer, max_len=cutoff_len,  sample=sample, seed=seed, category=category)
    # train_datasets.append(train_data4)
    # train_data5 = TitleHistory2SidSFTDataset(train_file=train_file, item_file=item_meta_path, index_file=sid_index_path, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category)
    # train_datasets.append(train_data5)
    train_data = ConcatDataset(train_datasets)
    # 验证集必须使用同样的数据字段，否则会出现训练和验证输入格式不一致。
    val_data = SidSFTDataset(train_file=eval_file, tokenizer=tokenizer, max_len=cutoff_len, sample=sample, seed=seed, category=category, history_adapter=history_adapter)
    # val_data = SFTData(train_file=eval_file, tokenizer=tokenizer, max_len=cutoff_len,  sample=20000, seed=seed, category=category)
    print("LOAD DATA FINISHED")    
    
    if resume_from_checkpoint:
        checkpoint_name = os.path.join(
            resume_from_checkpoint, "pytorch_model.bin"
        )  # Full checkpoint

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True
    
    sample_frac = 1
    hf_train_dataset = HFDataset.from_dict({k: [v[k] for v in train_data] for k in train_data[0].keys()})
    hf_train_dataset = hf_train_dataset.shuffle(seed=42).select(range(int(sample_frac * len(hf_train_dataset))))
    hf_val_dataset = HFDataset.from_dict({k: [v[k] for v in val_data] for k in val_data[0].keys()}).shuffle(seed=seed)
    hf_val_dataset = hf_val_dataset.shuffle(seed=42)

    print(hf_train_dataset)
    print(hf_val_dataset)
    eval_step = 0.05
    trainer = transformers.Trainer(
        # deepspeed=deepspeed,
        model=model,
        train_dataset=hf_train_dataset,
        eval_dataset=hf_val_dataset,
        args=transformers.TrainingArguments(
            # deepspeed=deepspeed,
            run_name=wandb_run_name,
            per_device_train_batch_size=micro_batch_size,
            per_device_eval_batch_size=micro_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=20,
            num_train_epochs=num_epochs,
            learning_rate=learning_rate,
            bf16=True,
            logging_steps=1,
            optim="adamw_torch",
            eval_strategy="steps",
            eval_steps=eval_step, 
            save_strategy="steps",
            save_steps=eval_step,
            output_dir=output_dir,
            save_total_limit=1,
            load_best_model_at_end=True,
            ddp_find_unused_parameters=False if ddp else None,
            group_by_length=group_by_length,
            report_to=report_to,
            # 开启历史模块时，Trainer 不能自动删掉自定义 history_* 字段；否则模型收不到它们。
            remove_unused_columns=not history_adapter,
        ),
        # 基线使用原始补齐器；改进版使用能同时补齐文本和历史商品的补齐器。
        data_collator=HistoryDataCollator(tokenizer) if history_adapter else transformers.DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        ),
        callbacks = [EarlyStoppingCallback(early_stopping_patience=3)],
        # optimizers=(optimizer, lr_scheduler) 
    )
    model.config.use_cache = False
    
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # Trainer 负责多卡场景下正确保存模型、配置和权重；最终目录额外保存 tokenizer，
    # 使其可被 evaluate.py 或另一台机器直接加载。
    trainer.save_model(output_dir)
    
    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.save_model(output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output_dir)



if __name__ == "__main__":
    fire.Fire(train)
