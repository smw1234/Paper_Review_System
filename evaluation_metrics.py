#指标计算函数

import json
from data_preprocess import validate_messages

def calculate_metrics(results: list[dict]) -> dict:
    """统计模型在整个评估数据集上的表现。"""

    # 数据集中的总样本数
    total = len(results)

    if total == 0:
        raise ValueError("没有可以评估的样本。")

    # JSON 语法正确的数量
    json_valid_count = 0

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

        # 先检查 JSON 语法
        try:
            predicted_answer = json.loads(prediction)

        except (ValueError, TypeError):
            invalid_count += 1
            # 当前样本格式错误，跳过评分误差计算
            continue

        json_valid_count += 1

        # 再检查字段和类型
        try:
            validate_messages(predicted_messages)
        except (ValueError, TypeError):
            invalid_count += 1
            continue

        # 完整结构合法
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

    # JSON 语法合格率
    json_valid_rate = json_valid_count / total

    # 审稿结构合格率
    schema_valid_rate = valid_count / total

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
        "json_valid_rate": round(json_valid_rate, 4),#JSON 格式合格率
        "schema_valid_rate": round(schema_valid_rate, 4),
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

def common_score_metrics(models: dict[str, dict]) -> dict:
    """按编号比较共同具有合法数值评分的样本，独立于其余字段格式。"""
    if not models:
        return {"count": 0, "models": {}}
    ids = set.intersection(*(set(rows) for rows in models.values()))
    pairs = []
    for i in sorted(ids):
        try:
            refs = [rows[i]["reference"]["score"] for rows in models.values()]
            scores = [json.loads(rows[i]["prediction"])["score"] for rows in models.values()]
            if len(set(refs)) != 1 or any(type(v) is not int or not 1 <= v <= 5 for v in refs + scores):
                continue
        except (ValueError, TypeError, KeyError):
            continue
        pairs.append((refs[0], scores))
    out = {}
    for j, name in enumerate(models):
        errors = [abs(scores[j] - ref) for ref, scores in pairs]
        out[name] = {
            "mae": round(sum(errors) / len(errors), 4) if errors else None,
            "score_accuracy": round(errors.count(0) / len(errors), 4) if errors else None,
        }
    return {"count": len(pairs), "models": out}


if __name__ == "__main__":

    # 模拟合法的审稿 JSON
    answer = {
        "score": 3,
        "score_reason": "实验设计基本合理。",
        "strengths": ["提供了实验对比。"],
        "issues": ["缺少统计分析。"],
        "suggestions": ["补充统计分析。"],
        "insufficient_information": [],
    }

    # 正常输出
    prediction = json.dumps(answer, ensure_ascii=False)

    # JSON 语法合法，但字段类型错误
    wrong_schema = json.dumps(
        {**answer, "insufficient_information": None},
        ensure_ascii=False,
    )

    # 模拟 5 条评估结果
    results = [
        {
            "prediction": prediction,
            "reference": {"score": 4},  # 误差为 1
            "elapsed_seconds": 10.0,
        },
        {
            "prediction": prediction,
            "reference": {"score": 3},  # 误差为 0
            "elapsed_seconds": 12.0,
        },
        {
            "prediction": wrong_schema,  # 字段类型错误
            "reference": {"score": 2},
            "elapsed_seconds": 8.0,
        },
        {
            "prediction": '{"score": 3,}',  # JSON 语法错误
            "reference": {"score": 2},
            "elapsed_seconds": 5.0,
        },
        {
            "prediction": None,  # 模拟生成失败
            "reference": {"score": 2},
            "elapsed_seconds": 2.0,
        },
    ]
    # 为每条测试样本补充 system 和 user 消息
    for result in results:
        result["prompt_messages"] = [
            {"role": "system", "content": "你是一名论文审稿人。"},
            {"role": "user", "content": "请审阅实验设计。"},
        ]

    metrics = calculate_metrics(results)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
