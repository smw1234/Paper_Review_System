#指标计算函数

import json
from data_preprocess import validate_messages

def calculate_metrics(results: list[dict]) -> dict:
    """统计模型在整个评估数据集上的表现。"""

    # 数据集中的总样本数
    total = len(results)

    if total == 0:
        raise ValueError("没有可以评估的样本。")

    # JSON 格式合法的样本数量
    valid_count = 0

    # JSON 格式不合法或生成失败的样本数量
    invalid_count = 0

    # 保存有效评分之间的绝对误差
    score_errors = []

    # 模型评分与参考评分完全一致的数量
    correct_score_count = 0

    # 保存每条样本的生成耗时
    generation_times = []

    for result in results:

        # 即使生成失败，只要记录了耗时，也纳入耗时统计
        elapsed = result.get("elapsed_seconds")

        if elapsed is not None:
            generation_times.append(elapsed)

        # 获取模型生成的原始文本
        prediction = result.get("prediction")

        # 获取人工或数据集提供的参考答案
        reference = result["reference"]

        # 获取模型实际收到的 system 和 user 消息
        prompt_messages = result["prompt_messages"]

        # 复用之前写好的格式校验函数
        predicted_messages = [
            *prompt_messages,
            {
                "role": "assistant",
                "content": prediction,
            },
        ]

        try:
            validate_messages(predicted_messages)

            # 格式校验成功后，把 JSON 字符串解析成字典
            predicted_answer = json.loads(prediction)

        except (ValueError, TypeError):
            invalid_count += 1

            # 当前样本格式错误，跳过评分误差计算
            continue

        # 格式合法，计数加 1
        valid_count += 1

        # 分别获取模型评分和参考评分
        predicted_score = predicted_answer["score"]
        reference_score = reference["score"]

        # 双方都有有效评分时才计算误差
        if predicted_score is not None and reference_score is not None:

            # 例如模型给 3 分，参考答案给 5 分，误差为 2
            error = abs(predicted_score - reference_score)

            score_errors.append(error)

            # 统计完全一致的评分
            if predicted_score == reference_score:
                correct_score_count += 1

    # 可以计算评分误差的样本数量
    scored_count = len(score_errors)

    # JSON 格式合格率
    json_valid_rate = valid_count / total

    # MAE 表示平均绝对误差
    mae = (
        sum(score_errors) / scored_count
        if scored_count > 0
        else None
    )

    # 评分完全一致率
    score_accuracy = (
        correct_score_count / scored_count
        if scored_count > 0
        else None
    )

    # 可以计算评分误差的样本占总样本的比例
    score_coverage = scored_count / total

    # 平均生成耗时，单位为秒
    average_time = (
        sum(generation_times) / len(generation_times)
        if generation_times
        else None
    )

    # 返回所有指标，方便后续保存到 JSON 文件
    return {
        "total": total,
        "valid_count": valid_count,#json格式合法数量
        "invalid_count": invalid_count,#json格式不合法数量
        "json_valid_rate": round(json_valid_rate, 4),#JSON 格式合格率
        "scored_count": scored_count,#评分有误差的样本数
        "score_coverage": round(score_coverage, 4),#误差样本比例
        "mae": round(mae, 4) if mae is not None else None,#平均绝对误差
        "score_accuracy": (
            round(score_accuracy, 4)
            if score_accuracy is not None
            else None
        ),#评分一致率
        "average_time_seconds": (
            round(average_time, 2)
            if average_time is not None
            else None
        ),#平均耗时
    }

if __name__ == "__main__":

    # 模拟模型生成的合法答案
    prediction = json.dumps(
        {
            "score": 3,
            "score_reason": "实验设计基本合理。",
            "strengths": ["提供了实验对比。"],
            "issues": ["缺少统计分析。"],
            "suggestions": ["补充统计分析。"],
            "insufficient_information": [],
        },
        ensure_ascii=False,
    )

    results = [
        {
            "prompt_messages": [
                {"role": "system", "content": "你是一名论文审稿人。"},
                {"role": "user", "content": "请审阅实验设计。"},
            ],
            "prediction": prediction,
            "reference": {"score": 4},
            "elapsed_seconds": 10.5,
        }
    ]

    metrics = calculate_metrics(results)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))

