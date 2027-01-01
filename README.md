# Paper Review System

基于 FastAPI、LangGraph 和大语言模型的论文辅助审稿系统。上传 PDF 后，系统按研究问题与贡献、研究方法、实验与评估、有效性与局限、结论五个维度生成结构化意见并汇总报告。

## 功能

- PDF 章节解析，提取文字、页面图像、表格和公式候选内容。
- 多 Agent 并行审阅，输出评分、优点、问题、建议及信息缺失说明。
- 实验评估 Agent 可使用分类指标工具。
- 实验与评估维度支持 Qwen3-1.7B + LoRA 本地推理及 DeepSeek。
- 提供 LoRA 训练、批量评估、断点保存及 Prompt × LoRA 消融实验脚本。

## 启动

准备 Python 环境并安装项目依赖，包括 FastAPI、Uvicorn、LangGraph、LangChain、PyMuPDF、pypdf、PyTorch、Transformers、PEFT、TRL 和 python-dotenv 等。PDF 上传还需要 python-multipart。

在项目根目录创建 .env，填写 DEEPSEEK_API_KEY。其他 Agent 仍使用 DeepSeek。请勿提交密钥。

在 config.py 中设置 pre_model 为本地 Qwen3-1.7B 目录，adapter_path 为 best_adapter 目录。适配器需配合基础模型使用。

```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

浏览器打开 http://127.0.0.1:8000 上传 PDF，最大 30 MB。

## 模型切换

实验与评估默认使用本地 LoRA。设置环境变量 EVALUATION_BACKEND=deepseek 可切回 DeepSeek。含页面图片时当前实现使用 DeepSeek 路径；本地 LoRA 仅处理文本。CPU 推理可能较慢。

## 实验结果

在 150 条测试样本上比较原始 Qwen3 和 LoRA，分别使用原始与增强提示。四组共同可解析且有数值评分的 108 条样本结果如下。

| 模型 | MAE ↓ | 评分一致率 ↑ |
|---|---:|---:|
| 原始 Qwen3 | 1.1389 | 55.56% |
| 原始 Qwen3 + 增强提示 | 1.1296 | 56.48% |
| LoRA | 0.4444 | 57.41% |
| LoRA + 增强提示 | 0.2500 | 76.85% |

共同子集排除了无法评分或无法解析的样本。全量格式合格率、覆盖率、耗时及错误案例见 [消融报告](results/prompt_lora_ablation_report.md)。DeepSeek 对比见 [重试汇总](results/test_batch_prompt2/comparison_retry_summary.json)，其中单独注明重试口径。

## 局限

- 训练数据包含模板化和合成样本，结果不能直接代表真实完整论文的审稿质量。
- 评分参考标签可能存在主观差异；结构合格不保证事实正确。
- PDF 图表和公式提取可能丢失信息。带图片的实验审稿走 DeepSeek。
- 完整 PDF 流程尚未在本次 LoRA 接入后进行端到端验证。
- 输出仅供辅助审阅，重要判断需结合原文人工核查。

## 主要文件

- main.py、static/：Web 服务与页面
- pdf_parser.py：PDF 解析
- review_graph.py、agents/：审稿工作流与各维度 Agent
- train.py、data_preprocess.py：LoRA 训练和数据处理
- evaluate.py、compare_models.py、evaluation_metrics.py：推理、比较和指标
- results/：实验报告与结果
