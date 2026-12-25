import json

from datasets import load_dataset
from transformers import AutoTokenizer

from config import ProjectConfig

# ReviewResult 中必须是字符串列表的字段。
LIST_FIELDS = (
    "strengths",
    "issues",
    "suggestions",
    "insufficient_information",
)

REVIEW_FIELDS = {"score", "score_reason", *LIST_FIELDS}

def validate_messages(messages):
    """检查对话格式，以及 assistant 中的审稿 JSON。"""
    if not isinstance(messages, list) or len(messages) != 3:
        raise ValueError("messages 必须包含三条消息。")

    # 逐条检查角色和内容，确保输入顺序正确。
    for message, expected_role in zip(messages, ("system", "user", "assistant")):
        if not isinstance(message, dict) or message.get("role") != expected_role:
            raise ValueError(f"此位置的角色应为 {expected_role}。")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{expected_role} 的 content 必须是非空字符串。")

    # load_dataset 已经解析了 JSONL 的外层结构。
    # assistant.content 仍是 JSON 字符串，需要单独解析检查。
    answer = json.loads(messages[2]["content"])

    if not isinstance(answer, dict) or set(answer) != REVIEW_FIELDS:
        raise ValueError("assistant 的 JSON 字段必须与 ReviewResult 一致。")

    # JSON 的 null 会被解析成 Python 的 None。
    # 用 type(score) is int 检查，避免 True 或 False 被当成整数。
    score = answer["score"]
    if score is not None and (type(score) is not int or not 1 <= score <= 5):
        raise ValueError("score 必须是 1～5 的整数或 null。")

    reason = answer["score_reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("score_reason 必须是非空字符串。")

    for field in LIST_FIELDS:
        items = answer[field]
        if not isinstance(items, list) or any(
            not isinstance(item, str) for item in items
        ):
            raise ValueError(f"{field} 必须是字符串列表。")

def prepare_datasets(config):
    """返回校验后的训练集、验证集和 Qwen3 分词器。"""
    tokenizer = AutoTokenizer.from_pretrained(
        str(config.pre_model),
        local_files_only=True,
    )

    # 把本地 JSONL 文件加载为 train 和 validation 两个数据集。
    dataset = load_dataset(
        "json",
        data_files={
            "train": str(config.train_path),
            "validation": str(config.val_path),
        },
    )
    #汇总训练集和验证集中的所有超长样本
    overlength = []

    for split_name, split in dataset.items():
        if len(split) == 0:
            raise ValueError(f"{split_name} 数据集为空。")
        #记录当前数据集每条样本的 token 数
        lengths = []
        #当前数据集的超长样本计数，从 0 开始
        too_long_count = 0

        for sample_number, sample in enumerate(split, start=1):
            messages = sample.get("messages")

            try:
                validate_messages(messages)
            except ValueError as exc:
                # 保留数据集名称和样本编号，定位出错的记录。
                raise ValueError(
                    f"{split_name} 第 {sample_number} 条样本有误：{exc}"
                ) from exc

            # 这里套用模板仅用于长度统计。
            #用 Qwen3 的聊天模板把三条消息拼成一段文本
            # 三条消息都在样本中，所以不追加新的 assistant 开场标记。
            formatted_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=config.enable_thinking,
            )

            # 聊天模板已经加了角色和结束标记，分词时避免重复添加。
            token_ids = tokenizer(
                formatted_text,
                add_special_tokens=False,
                truncation=False,
            )["input_ids"]

            token_count = len(token_ids)
            lengths.append(token_count)

            # 记录超长样本，避免训练时把 assistant 的 JSON 截断。
            if token_count > config.max_length:
                too_long_count += 1
                overlength.append((split_name, sample_number, token_count))

        print(
            f"{split_name} | 样本数 {len(split)} | "
            f"平均 {sum(lengths) / len(lengths):.1f} tokens | "
            f"最长 {max(lengths)} tokens | "
            f"超过 {config.max_length} 的样本 {too_long_count} 条"
        )

    if overlength:
        examples = ", ".join(
            f"{split} 第 {number} 条 ({length} tokens)"
            for split, number, length in overlength[:5]
        )
        raise ValueError(
            f"共 {len(overlength)} 条样本超长。前几条为 {examples}。"
            "请缩短对应的 user 材料，或根据内存情况调整 max_length。"
        )

    return dataset["train"], dataset["validation"], tokenizer


if __name__ == "__main__":
    # 单独运行这个文件即可检查数据和长度。
    config = ProjectConfig()
    prepare_datasets(config)