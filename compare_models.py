#1. 对比微调前后的model
#2. 接入agent
#3. 运行并保存结果
#4. 计算指标
import gc
import time
from typing import TypedDict, Any

import torch

from config import ProjectConfig
from evaluate import (
    load_eval_samples,
    load_model_and_tokenizer,
    generate_review,
)
from evaluation_metrics import calculate_metrics
from pathlib import Path
import json

from dotenv import load_dotenv

# 必须在导入 Agent 前加载环境变量
load_dotenv()

from agents.evaluation_agent import evaluation_agent

class EvaluationResult(TypedDict):
    """保存单条样本的模型评估结果。"""

    # 模型接收的 system 和 user 消息
    prompt_messages: list[dict[str, str]]

    # 模型生成的审稿回答
    prediction: str | None

    # 数据集中的参考答案
    reference: dict[str, Any]

    # 模型生成耗时，单位为秒
    elapsed_seconds: float | None


def save_result(result: EvaluationResult, file_path: Path, index: int):
    """将单条评估结果追加保存到 JSONL 文件。"""

    # 自动创建结果目录
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # 添加样本编号，方便后续定位和比较
    record = {
        "sample_id": index,
        **result,
    }

    # a 表示追加写入，保留之前的结果
    with file_path.open("a", encoding="utf-8") as file:

        # 每行保存一条 JSON，保留中文
        file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"第 {index} 条结果已保存")

def evaluate_one_model(
    config,
    samples,
    use_lora: bool,
    result_path: Path,
) -> list[EvaluationResult]:
    """让指定模型逐条回答，并记录评估结果。"""

    model_name = "LoRA 模型" if use_lora else "原始模型"
    print(f"\n正在加载{model_name}……")

    # 复用 evaluate.py 中已有的模型加载函数
    model, tokenizer = load_model_and_tokenizer(
        config,
        use_lora=use_lora,
    )
    # 保存当前模型在所有样本上的结果
    results: list[EvaluationResult] = []
    try:
        # 逐条评估，编号从 1 开始
        for index, sample in enumerate(samples, start=1):

            print(f"{model_name}：正在评估 {index}/{len(samples)}")

            # 开始记录生成耗时
            start_time = time.perf_counter()

            try:
                # 只把 system 和 user 输入模型
                prediction = generate_review(
                    model,
                    tokenizer,
                    sample["prompt_messages"],
                    config,
                )

                # print(f"第 {index} 条模型输出：\n{prediction}\n")

            except Exception as exc:
                # 生成失败时记录错误，继续处理后续样本
                print(f"第 {index} 条生成失败：{exc}")
                prediction = None

            # 计算当前样本生成耗时
            elapsed = time.perf_counter() - start_time

            # 组织单条评估结果
            result: EvaluationResult = {
                "prompt_messages": sample["prompt_messages"],
                "prediction": prediction,
                "reference": sample["reference"],
                "elapsed_seconds": elapsed,
            }

            # 加入结果列表
            results.append(result)

            # 每完成一条就立即保存
            save_result(result, result_path, index)
    finally:
        # 评估结束后释放当前模型，避免两个模型同时占用内存
        del model
        del tokenizer
        gc.collect()

        # 使用 CUDA 时释放 PyTorch 中未使用的显存缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results

def evaluate_agent(samples,result_path: Path) -> list[EvaluationResult]:
    """使用原来的 Evaluation Agent 评估相同样本。"""

    results: list[EvaluationResult] = []

    for index, sample in enumerate(samples, start=1):

        print(f"DeepSeek Agent：正在评估 {index}/{len(samples)}")

        # 提取 user 中的论文材料
        evaluation_text = sample["prompt_messages"][1]["content"]

        # 记录调用开始时间
        start_time = time.perf_counter()

        try:
            # 调用项目现有的 Evaluation Agent
            # 当前测试集只有文本，因此无需传入图片
            review = evaluation_agent(evaluation_text)

            # Agent 返回字典，转换成 JSON 字符串
            # 保持与 Qwen 模型输出格式一致
            prediction = json.dumps(
                review,
                ensure_ascii=False,
            )

            # print(f"第 {index} 条 Agent 输出：\n{prediction}\n")

        except Exception as exc:
            # 单条调用失败后继续评估下一条
            print(f"第 {index} 条 Agent 调用失败：{exc}")
            prediction = None

        # 计算本次调用耗时
        elapsed = time.perf_counter() - start_time

        # 使用相同的结果结构
        result: EvaluationResult = {
            "prompt_messages": sample["prompt_messages"],
            "prediction": prediction,
            "reference": sample["reference"],
            "elapsed_seconds": elapsed,
        }

        results.append(result)
        save_result(result, result_path, index)

    return results

def main():
    """比较原始 Qwen3 和 LoRA 微调模型。"""

    config = ProjectConfig()

    # 先使用验证集调试比较流程
    # 流程确认正确后，正式评估时改成 config.test_path
    samples = load_eval_samples(config.val_path)

    # 调试期间先取 1条，避免 CPU 长时间运行
    # 正式评估时删除这一行，使用完整数据集
    samples = samples[:10]

    # 项目根目录下的评估结果文件夹
    result_dir = Path(__file__).resolve().parent / "results" / "val"

    print(f"本次共评估 {len(samples)} 条样本")

    # ==========================
    # 原始 Qwen3
    # ==========================

    base_results = evaluate_one_model(
        config,
        samples,
        use_lora=False,
        result_path=result_dir / "base_results.jsonl",
    )

    # 使用你写好的指标函数
    base_metrics = calculate_metrics(base_results)

    # ==========================
    # Qwen3 + LoRA
    # ==========================

    lora_results = evaluate_one_model(
        config,
        samples,
        use_lora=True,
        result_path=result_dir / "lora_results.jsonl",
    )

    lora_metrics = calculate_metrics(lora_results)

    # ==========================
    # DeepSeek Evaluation Agent
    # ==========================

    agent_results = evaluate_agent(
        samples,
        result_path=result_dir / "agent_results.jsonl",
    )

    agent_metrics = calculate_metrics(agent_results)

    # 汇总三个方案的指标
    summary = {
        "base": base_metrics,
        "lora": lora_metrics,
        "deepseek_agent": agent_metrics,
    }

    # 创建目录
    result_dir.mkdir(parents=True, exist_ok=True)
    # 保存汇总结果
    summary_path = result_dir / "comparison_summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print(f"汇总指标已保存至 {summary_path}")

    # ==========================
    # 输出比较结果
    # ==========================

    print("\n========== 原始模型 ==========")
    print(base_metrics)

    print("\n========== LoRA 模型 ==========")
    print(lora_metrics)

    print("\n========== DeepSeek Agent ==========")

    print(
        json.dumps(
            agent_metrics,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()





