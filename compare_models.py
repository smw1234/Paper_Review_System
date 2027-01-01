"""分批比较模型，逐条保存结果并累计计算指标。"""
import gc
import json
import time
from pathlib import Path

import torch
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from config import ProjectConfig
from evaluate import load_eval_samples, load_model_and_tokenizer, generate_review
from evaluation_metrics import calculate_metrics, common_score_metrics
from agents.evaluation_agent import evaluation_agent

# 默认验证集，正式测试时改为 test。
SPLIT = "test"
BATCH_SIZE = 20


def load_saved_results(path):
    """读取已有结果，使用原始样本编号索引。"""
    saved = {}
    if not path.exists():
        return saved
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                index = row["sample_id"]
                if type(index) is not int or index < 1:
                    raise ValueError("编号无效")
                if index in saved and saved[index].get("prediction") and not saved[index].get("error"):
                    raise ValueError("已成功的编号重复")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path} 第 {line_no} 行有误，请先备份并检查") from exc
            saved[index] = row
    return saved


def save_result(path, index, result):
    """追加记录；读取时同一编号的失败记录由后续重试结果替代。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"sample_id": index, **result}, ensure_ascii=False) + "\n")


def pending_samples(samples, saved):
    """核对已有记录并选出下一批未记录的样本。"""
    for i, row in saved.items():
        if i > len(samples) or row.get("prompt_messages") != samples[i-1]["prompt_messages"] or row.get("reference") != samples[i-1]["reference"]:
            raise ValueError(f"已保存的第 {i} 条与当前数据不一致，请使用新目录")
    # 只有实际取得非空输出的记录才跳过，失败记录下次重试。
    return [(i, s) for i, s in enumerate(samples, 1)
            if i not in saved or not saved[i].get("prediction") or saved[i].get("error")][:BATCH_SIZE]


def evaluate_one_model(config, samples, use_lora, path, use_format_prompt=True):
    """按顺序加载模型，逐条生成并保存。"""
    pending = pending_samples(samples, load_saved_results(path))
    if not pending:
        print(f"{path.name} 已完成")
        return
    model, tokenizer = load_model_and_tokenizer(config, use_lora=use_lora)
    try:
        for i, sample in pending:
            print(f"{path.name}：{i}/{len(samples)}", flush=True)
            start = time.perf_counter()
            error = None
            prediction = None
            try:
                prediction = generate_review(model, tokenizer, sample["prompt_messages"], config, use_format_prompt=use_format_prompt)
                from data_preprocess import validate_messages
                validate_messages([*sample["prompt_messages"], {"role": "assistant", "content": prediction}])
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                print(f"生成或格式校验失败：{error}")
            save_result(path, i, {
                "prompt_messages": sample["prompt_messages"],
                "reference": sample["reference"],
                "prediction": prediction,
                "error": error,
                "elapsed_seconds": time.perf_counter() - start,
            })
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def evaluate_agent(samples, path):
    """调用 DeepSeek 并逐条保存。"""
    for i, sample in pending_samples(samples, load_saved_results(path)):
        print(f"DeepSeek：{i}/{len(samples)}", flush=True)
        start = time.perf_counter()
        error = None
        try:
            review = evaluation_agent(sample["prompt_messages"][1]["content"])
            prediction = json.dumps(review, ensure_ascii=False)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"Agent 第 {i} 条失败：{error}", flush=True)
            prediction = None
        save_result(path, i, {
            "prompt_messages": sample["prompt_messages"],
            "reference": sample["reference"],
            "prediction": prediction,
            "error": error,
            "elapsed_seconds": time.perf_counter() - start,
        })


def summarize(samples, paths, directory):
    """计算累计指标，并汇总三个方案共同记录的编号。"""
    records = {name: load_saved_results(path) for name, path in paths.items()}
    for name, saved in records.items():
        pending_samples(samples, saved)  # 核对数据对应关系
    common = set.intersection(*(set(rows) for rows in records.values()))
    summary = {"dataset_size": len(samples), "common_completed_count": len(common),
               "models": {}, "common_completed_metrics": {}}
    for name, rows in records.items():
        summary["models"][name] = {
            "completed_count": len(rows),
            "failed_count": sum(r.get("prediction") is None for r in rows.values()),
            "metrics": calculate_metrics([rows[i] for i in sorted(rows)]) if rows else None,
        }
        summary["common_completed_metrics"][name] = (
            calculate_metrics([rows[i] for i in sorted(common)]) if common else None
        )
    # 严格结构指标仍保留，额外比较共同数值评分。
    summary["common_numeric_base_lora"] = common_score_metrics(
        {k: records[k] for k in ("base", "lora")}
    )
    summary["common_numeric_all"] = common_score_metrics(records)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "comparison_summary.json"
    temp = directory / "comparison_summary.tmp"
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(target)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    if SPLIT not in ("val", "test") or BATCH_SIZE < 1:
        raise ValueError("请检查 SPLIT 和 BATCH_SIZE")
    config = ProjectConfig()
    samples = load_eval_samples(config.val_path if SPLIT == "val" else config.test_path)
    directory = ROOT / "results" / (SPLIT + "_ablation_original")
    paths = {name: directory / f"{name}_results.jsonl" for name in ("base", "lora")}
    print(f"原始 Prompt 消融：{len(samples)} 条，跳过成功记录并重试失败记录", flush=True)
    try:
        evaluate_one_model(config, samples, False, paths["base"], use_format_prompt=False)
        evaluate_one_model(config, samples, True, paths["lora"], use_format_prompt=False)
    finally:
        # 两组原始 Prompt 的指标，增强组沿用已保存的结果。
        rows = {n: load_saved_results(p) for n, p in paths.items()}
        summary = {"original_prompt": {
            n: calculate_metrics(list(r.values())) if r else None for n, r in rows.items()
        }, "common_numeric_original": common_score_metrics(rows)}
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "comparison_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
