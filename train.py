from config import ProjectConfig
from data_preprocess import prepare_datasets
import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, TaskType
from trl import SFTConfig, SFTTrainer

def main():
    config = ProjectConfig()
    # 加载并校验数据，按顺序接收训练集、验证集和分词器。
    train_dataset, eval_dataset, tokenizer = prepare_datasets(config)
    #从配置指定的本地目录加载 Qwen3-1.7B
    # 本机先用 CPU 跑，显式使用 float32 加载权重
    print(f"正在加载模型：{config.pre_model}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(config.pre_model),
        local_files_only=True,
        dtype=torch.float32,
    )

    print(f"模型加载完成：{model.config.model_type}")
    # 创建 LoRA 配置，下一步会交给 SFTTrainer。
    lora_config = LoraConfig(
        # Qwen3 的训练任务是根据前面的 token 预测下一个 token。
        task_type=TaskType.CAUSAL_LM,
        # LoRA 低秩矩阵的秩， 8。
        r=config.lora_rank,
        # 控制 LoRA 分支对原模型输出的影响大小。
        lora_alpha=config.lora_alpha,
        # LoRA 分支训练时使用的 dropout 概率。
        lora_dropout=config.lora_dropout,

        # 给注意力层的查询和值投影添加 LoRA，分别对应 q_proj 和 v_proj。
        target_modules=config.lora_target_modules,
    )
    #创建 SFTTrainer 并开始训练
    # 配置批大小、训练轮数和参数更新方式。
    training_args = SFTConfig(
        output_dir=str(config.output_dir),
        seed=config.seed,
        use_cpu=config.device == "cpu",
        # 延续上一步的 float32 设置。
        fp16=False,
        bf16=False,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.num_train_epochs,
        learning_rate=config.learning_rate,
        # 按当前设置估算约 250 次参数更新，取约 5% 做预热。
        # 如果改了训练轮数、批大小或累积步数，可以重新计算。
        warmup_steps=13,

        # 限制整条训练样本的长度，只对 assistant 答案计算损失。
        max_length=config.max_length,
        assistant_only_loss=config.assistant_only_loss,

        # 控制日志、验证和检查点保存。
        logging_steps=config.logging_steps,
        eval_strategy=config.eval_strategy,
        save_strategy=config.save_strategy,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
    )
    # 把前面准备好的对象交给训练器。
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    #确认已加上 LoRA，并查看有多少参数参与训练。
    trainer.model.print_trainable_parameters()

    # 开始训练。
    trainer.train()
    # 单独保存训练选中的适配器，方便后续评估时加载。
    best_adapter_dir = config.output_dir / "best_adapter"
    # 保存当前模型的 LoRA 权重和适配器配置。
    trainer.model.save_pretrained(str(best_adapter_dir))
    # 一起保存训练时使用的分词器和聊天模板。
    trainer.processing_class.save_pretrained(str(best_adapter_dir))
    print(f"LoRA 适配器已保存到：{best_adapter_dir}")




if __name__ == '__main__':
    main()