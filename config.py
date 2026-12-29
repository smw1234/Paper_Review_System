from pathlib import Path

import torch


class ProjectConfig(object):
    def __init__(self):
        # 固定随机种子
        self.seed = 42
        #定义是否使用gpu
        self.device='cuda:0' if torch.cuda.is_available() else 'cpu'
        # 项目根目录和本地 Qwen3-1.7B 模型目录。
        project_dir = Path(__file__).resolve().parent
        self.pre_model = Path(r"D:\Models\Qwen3-1.7B")
        #定义训练集、验证集和测试集的路径
        data_dir = project_dir / "data"
        self.train_path = data_dir / "train.jsonl"
        self.val_path = data_dir / "val.jsonl"
        self.test_path = data_dir / "test.jsonl"
        # LoRA 适配器、训练日志和检查点的输出目录。
        self.output_dir = project_dir / "checkpoints" / "qwen3_review_lora"
        # LoRA 的秩、缩放系数和 dropout 概率。
        self.lora_rank = 8
        self.lora_alpha = 16
        self.lora_dropout = 0.05
        # 在 Qwen3 注意力层的查询和值投影上添加 LoRA。
        self.lora_target_modules = ["q_proj", "v_proj"]
        # 每个设备每批处理的样本数。先用 1 降低内存压力。
        self.train_batch_size = 1
        self.eval_batch_size = 1
        # 单设备、每批 1 条时，通常累计 8 条样本再更新一次参数。
        self.gradient_accumulation_steps = 8
        # 训练轮数和 LoRA 参数的学习率。
        self.num_train_epochs = 1
        self.learning_rate = 1e-4
        # 按总优化步数的 5% 做学习率预热。
        self.warmup_ratio = 0.05
        # 整条训练样本的 token 上限，包括聊天模板、提示词和答案。
        # 2048 是初始设定，统计数据长度后确认，预处理时保留完整 JSON 答案。
        self.max_length = 2048
        # 只对 assistant 答案计算训练损失。
        self.assistant_only_loss = True
        # 每 10 个优化步骤记录一次训练日志。
        self.logging_steps = 10
        # 每轮结束后评估并保存检查点，最多保留 2 个。
        self.eval_strategy = "epoch"
        self.save_strategy = "epoch"
        self.save_total_limit = 2
        # 训练结束后加载验证损失最低的检查点。
        self.load_best_model_at_end = True
        self.metric_for_best_model = "eval_loss"
        self.greater_is_better = False
        # 预测时关闭思考模式，最多生成 512 个新 token。
        self.enable_thinking = False
        self.max_new_tokens = 512
        # 训练完成后保存的 LoRA 权重目录
        self.adapter_path = (
            r"C:\Users\Lenovo\PycharmProjects\Paper_Review_System"
            r"\checkpoints\qwen3_review_lora\best_adapter"
        )