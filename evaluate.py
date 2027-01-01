import json

from peft import PeftModel

from config import ProjectConfig
from data_preprocess import validate_messages
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_eval_samples(data_path):
    """读取评估样本，分别保存模型输入和参考答案。"""
    samples = []

    with data_path.open("r", encoding="utf-8") as file:
        # JSONL 每行是一条样本，行号从 1 开始，方便定位错误。
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                # 解析外层 JSON，取出 system、user、assistant 三条消息。
                record = json.loads(line)
                messages = record["messages"]
                #检查一下
                validate_messages(messages)

                # 前两条是 system 和 user，保留原来的消息结构。
                prompt_messages = messages[:2]

                # 第三条是参考答案。把其中的 JSON 字符串解析成字典，
                # 后续可以直接用 reference["score"] 取参考分数。
                reference = json.loads(messages[2]["content"])

            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{data_path} 第 {line_number} 行有误：{exc}") from exc

            samples.append({
                "prompt_messages": prompt_messages,
                "reference": reference,
            })

    if not samples:
        raise ValueError(f"{data_path} 没有可用的评估样本。")

    return samples

def load_model_and_tokenizer(config,use_lora=False):
    """加载评估时使用的分词器和原始模型。"""
    model_path = str(config.pre_model)


    # 从 D 盘的模型目录读取分词器，后面用它处理 system 和 user。
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )

    # 加载原始 Qwen3 权重，并放到配置指定的设备上。
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.float32,
    )

    # 如果需要评估微调后的模型，就加载 LoRA 权重
    if use_lora:
        model = PeftModel.from_pretrained(
            model,
            str(config.adapter_path),
            local_files_only=True,
        )
        print("已加载 LoRA 微调权重")
    else:
        print("已加载原始模型")
    model = model.to(config.device)

    # 切换到评估模式，关闭 dropout 等训练时的行为。
    model.eval()

    return model, tokenizer

def generate_review(model, tokenizer, prompt_messages, config, use_format_prompt=True):
    """根据 system 和 user 消息生成审稿回答。"""

    # 原始模型和 LoRA 模型共用的格式要求
    format_instruction = """
    输出格式要求：
    1. 只输出一个合法的 JSON 对象，不输出 Markdown 或额外解释。
    2. 必须包含 score、score_reason、strengths、issues、
       suggestions、insufficient_information 六个字段。
    3. score 必须为 1～5 的整数，无法评分时为 null。
    4. score_reason 必须为非空字符串。
    5. strengths、issues、suggestions、insufficient_information
       必须为字符串数组。
    6. 数组没有内容时输出 []，禁止输出 null。
        评分规则：
    - 1分：核心实验设计存在重大缺陷，主要结论缺乏支持。
    - 2分：存在明显问题，但仍有部分有效实验依据。
    - 3分：实验基本合理，存在需要解决的重要问题。
    - 4分：实验总体充分，仅有少量局限。
    - 5分：在提供的材料范围内，实验充分且结论有充分支持。
    
    无法评分规则：
    - 只要已有足够证据评价实验设计或结果，就给出数值评分。
    - 部分信息缺失时，写入 insufficient_information。
    - 只有背景、计划或无法形成实质判断的零散材料时，
      才使用 null。
    """

    # 复制消息，避免修改数据集中的原始提示词
    messages = [msg.copy() for msg in prompt_messages]

    # 将公共格式要求添加到 system 消息
    if use_format_prompt:
        messages[0]["content"] += "\n" + format_instruction

    # 套用 Qwen3 的聊天模板，并在末尾加上 assistant 的开场标记。
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=config.enable_thinking,
    )

    # 将提示词转成张量，并放到和模型相同的设备上。
    # 模板已经加入了特殊标记，所以分词时无需重复添加。
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)

    # 记录提示词占了多少个 token。
    prompt_length = inputs["input_ids"].shape[1]

    # 关推理时无需计算梯度。闭随机采样，方便之后做对照。
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=False,
        )

    # generate 返回的序列包含原提示词和新增回答，只取新增部分。
    answer_ids = output_ids[0, prompt_length:]
    return tokenizer.decode(answer_ids, skip_special_tokens=True).strip()

def compare_review(prediction, sample):
    """检查模型生成的审稿答案，并与参考分数对比。"""

    # 把预测答案放到 assistant 位置，复用已有的格式校验。
    predicted_messages = [
        *sample["prompt_messages"],
        {"role": "assistant", "content": prediction},
    ]

    try:
        validate_messages(predicted_messages)
    except ValueError as exc:
        print(f"预测答案格式有误：{exc}")
        return

    # JSON 的 null 解析后是 None。
    predicted_score = json.loads(prediction)["score"]
    reference_score = sample["reference"]["score"]

    print("预测答案格式合法")
    print(f"模型评分：{predicted_score}")
    print(f"参考评分：{reference_score}")

    # 只有两边都有数值评分时，才计算分数差。
    if predicted_score is None or reference_score is None:
        print(f"是否都判断为无法评分：{predicted_score is None and reference_score is None}")
    else:
        print(f"评分绝对误差：{abs(predicted_score - reference_score)}")

def main():
    config = ProjectConfig()
    samples = load_eval_samples(config.val_path)

    # 先确认读取成功，并检查第一条样本拆分后的结果。
    print(f"读取到 {len(samples)} 条验证样本")
    print("输入角色：", [msg["role"] for msg in samples[0]["prompt_messages"]])
    print("参考分数：", samples[0]["reference"]["score"])

    # 准备后面生成回答要用的模型和分词器。
    model, tokenizer = load_model_and_tokenizer(config,use_lora=True)
    print(f"模型加载完成，设备为 {model.device}")

    # 先取验证集第一条，只把 system 和 user 交给模型。
    sample = samples[0]
    prediction = generate_review(
        model,
        tokenizer,
        sample["prompt_messages"],
        config,
    )

    print("模型生成的审稿回答")
    print(prediction)
    # 检查预测 JSON 的格式。格式合法时，再与参考评分对比。
    compare_review(prediction, sample)


if __name__ == "__main__":
    main()