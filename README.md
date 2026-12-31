# 智能通话分析方案推荐 Agent

把一通售前电话变成一份可以直接发给客户的方案 PPT。

销售上传通话录音（或转写稿、扫描件、需求文档），系统提取客户需求，从产品、案例、痛点三个知识库里检索依据，组装方案并逐句校验，最后渲染成 `.pptx`。方案里的参数和效果数据必须来自知识库并标明出处，大模型只负责组织表达。

> **关于数据**：仓库里的公司、产品型号、客户、案例和参数**全部是虚构的模拟数据**。原项目来自实习期间的业务场景，公开版已去除真实公司信息与资料。

## 运行效果

<!-- SHOTS:BEGIN -->
> 下图的录音转写和 OCR 由 FunASR、PaddleOCR 实际识别；需求提取和方案生成走的是**离线规则链**，没有调用大模型。录音由语音合成软件朗读模拟对话得到。

**1. 上传通话录音，自动转写并区分销售与客户**

![录音转写](docs/images/01_asr.png)

**2. 提取需求画像：每个字段带置信度和原文依据，销售可直接修改**

![需求画像](docs/images/03_need.png)

**3. 生成方案：参数、案例和效果数据都标明知识库出处**

![方案生成](docs/images/04_proposal.png)

**4. 输出可编辑的 PPT**

![方案 PPT](docs/images/08_slides.png)

<details>
<summary>更多截图：转写明细、OCR、全链路 Trace、接口文档</summary>

![转写明细](docs/images/02_transcript.png)

![OCR 识别扫描件](docs/images/07_ocr.png)

![全链路 Trace](docs/images/05_trace.png)

![接口文档](docs/images/06_api.png)

</details>
<!-- SHOTS:END -->

## 流程

```mermaid
flowchart LR
    A[录音 / 转写稿 / 扫描件 / 文档] --> B[FunASR 转写<br/>PaddleOCR 识别]
    B --> C[需求提取<br/>9 字段画像 + 置信度]
    C --> D[Query 改写]
    D --> E1[产品库]
    D --> E2[案例库]
    D --> E3[痛点库]
    E1 & E2 & E3 --> F[方案组装<br/>强制来源引用]
    F --> G{Harness 校验<br/>规则 + 大模型复核}
    G -- 不合规 --> H[只重写被点名的段落]
    H --> G
    G -- 通过 --> I[PPT 渲染] --> J[PPTEval 评分]
```

流程用 LangGraph 的 StateGraph 编排。步骤都能预先确定，所以用固定工作流，没有用自主规划的 Agent。

## 设计要点

| 问题 | 做法 |
| --- | --- |
| 大模型会编造参数和效果 | 数字和参数只能来自知识库命中。校验时回到该型号自己的条目逐项核对，对不上就替换为「待确认」 |
| 正则拦不住口语化的违规说法 | 规则放行的文字再交给另一个模型按同一份规则定义复核；违规段落先退回重写，仍不合规才换成兜底话术 |
| 需求提取不确定时容易瞎填 | 每个字段带置信度（明确 / 推测 / 未提及）和原文依据，销售可以直接改，改过的值不会被自动提取覆盖 |
| 检索只靠向量容易漏 | BM25 + 向量召回，RRF 融合，再用重排模型排序；行业条件在截断前过滤 |
| 外部服务不可用 | 每个依赖都有本地替代，没有 Key 也能跑完整流程。发生降级会记进指标、审计日志和方案提醒，不会悄悄变差 |
| 换公司模板成本高 | 按占位符结构识别 PPT 版式，上传一份 `.pptx` 即可沿用母版和配色 |

更详细的设计取舍、踩坑和实测过程见 [docs/DESIGN.md](docs/DESIGN.md)。

## 评测结果

| 环节 | 指标 | 结果 | 口径 |
| --- | --- | --- | --- |
| 需求提取 | 字段准确率 | **91.1%**（812 / 891） | 100 段测试通话，其中 1 段调用失败未计分；qwen3.8-max |
| 违规拦截 | 拦截率 | 39.4% → **97.4%** | 仅规则 → 规则 + 大模型复核（qwen-plus） |
| 违规拦截 | 误拦率 | 6.0% → 7.2% | 同上，238 条对抗样本 |
| 案例检索 | Hit@1 | 0.59 → **0.91** | 只看检索层；词面重排 → 云端重排 |
| 自动化测试 | 用例 | **390 通过** | 全程离线，不调用外部接口 |

解读这些数字时请注意：

- 评测对话和参考答案由大模型根据模拟知识库生成，**没有经过业务人员复核**，不能代表真实通话上的表现。
- 需要大模型的几项是脱敏前测得的，脱敏只替换了公司名、型号名和部分参数。离线规则链在脱敏前后做过对比：违规拦截和需求提取结果完全一致，产品和痛点检索有几个百分点的波动。
- 产品推荐仍是短板：完整流程的首位命中率约 0.61，主要误差在选型规则。
- 需求提取里「客户关注点」最弱，100 段里只有 57 段完全一致。

## 快速开始

```bash
git clone https://github.com/XSM616/call-intelligence-agent.git
cd call-intelligence-agent
conda env create -f environment.yml
conda activate call-agent

# 销售工作台
streamlit run frontend/app.py
```

不配置任何 Key 就能运行，此时走本地规则链。侧边栏点「载入样本」即可体验。

接口服务与测试：

```bash
cd backend
python -m uvicorn src.api.main:app --port 8080   # 文档在 http://localhost:8080/docs
python -m pytest tests/ -q
```

### 接入大模型

复制 `.env.example` 为 `.env`，填写：

```ini
LLM_PROVIDER=dashscope
LLM_MODEL=qwen3.8-max
LLM_API_KEY=你的 Key
EMBEDDING_PROVIDER=dashscope
RERANK_PROVIDER=dashscope
HARNESS_GUARD_MODEL=qwen-plus
PPT_TEMPLATE=示例科技_方案模板.pptx
```

也支持 vLLM 和其他 OpenAI 兼容接口。

### 语音识别与 OCR（可选）

```bash
pip install funasr modelscope torch torchaudio      # 录音转写 + 说话人分离
pip install paddleocr paddlepaddle pypdfium2        # 图片与扫描件
```

然后在 `.env` 里设 `ASR_PROVIDER=funasr`、`OCR_PROVIDER=auto`。模型在首次使用时自动下载，语音模型约 2GB；访问 ModelScope 不畅时设 `ASR_HUB=hf`。

### Docker

```bash
cp deploy/.env.example deploy/.env
docker compose -f deploy/docker-compose.yml up -d --build
```

## 目录

```
backend/
  src/agents/         业务节点：转写、需求提取、检索、方案组装、PPT 渲染
  src/core/           配置与降级、检索、切块、OCR、文档解析、脱敏
  src/graph/          LangGraph 工作流
  src/harness/        合规校验：规则与语义复核
  src/eval/           需求提取、检索、违规拦截、PPT 评测
  src/observability/  指标、审计日志、降级记录
  src/api/            FastAPI 接口与鉴权
  data/               模拟知识库与评测集
frontend/             Streamlit 销售工作台
deploy/               Docker、Prometheus、Grafana
docs/DESIGN.md        设计与实测记录
```

## 已知限制

- Milvus 目前只写入不查询，向量检索走内存。
- `/api/transcribe` 的 `document_path` 会读取服务器本地文件，只适合可信内网；对外部署请只开放上传接口。
- 说话人分离按「先开口的是销售」来对应角色，客户先说话时会标反。
- 语音识别对同音词和中英混合术语仍会出错，靠术语词典纠正一部分。
- 实时通话辅助、PDF 导出和多方案对比尚未实现。

## 技术栈

Python 3.11 · LangGraph · FastAPI · Streamlit · FunASR · PaddleOCR · 通义千问 / vLLM · BM25 + 向量 + RRF + 重排 · python-pptx · Redis · Prometheus / Grafana · Docker
