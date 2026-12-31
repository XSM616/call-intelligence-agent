# 设计与实测记录

> 开发过程中的详细记录：设计取舍、实测数字、踩过的坑。快速了解请看[项目首页](../README.md)。
>
> 公开仓库里的公司、型号、客户和参数均为虚构。下文的实测数字是**脱敏前**在本机跑出来的历史记录，
> 其中的用例数、耗时对应当时的版本。PRD 与技术规格（文中的「需求文档」「spec」）是内部文档，未公开。

---

## 快速开始（conda）

### 1. 建环境

```bash
conda env create -f environment.yml
```

或者手动建（等价）：

```bash
conda create -n call-agent python=3.11 -y
```

### 2. 激活

```bash
conda activate call-agent
```

> **PowerShell 里如果提示 `conda: 无法将...识别` 或激活不生效**，
> 说明 PowerShell 还没初始化过 conda，先执行一次（只需一次，之后重开终端即可）：
>
> ```bash
> conda init powershell
> ```
>
> 或者直接用「Anaconda Prompt」，那里默认已经初始化好。

### 3. 装依赖

```bash
pip install -r backend/requirements.txt
```

> 国内网络直连 PyPI 容易超时（实测会卡在 `pyyaml` 之类的包上重试到失败）。
> 加清华镜像会快很多：
>
> ```bash
> pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -r backend/requirements.txt
> ```
>
> 想一劳永逸就写进全局配置：
>
> ```bash
> pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
> ```

**可选：扫描件 PDF / 图片输入的 OCR**（不装则这两类文件会给出安装提示，其余格式不受影响）：

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple pypdfium2 paddleocr paddlepaddle
```

细节见下方「多格式输入 → OCR」一节（含 PP-OCRv6 / PP-StructureV3 的取舍）。

### 4. 跑起来

以下命令都假设已经 `conda activate call-agent`，且当前目录是
`call-intelligence-agent/`（每条命令自带 `cd`，可以直接复制）。

验收自检（不需要任何外部服务，纯规则链路，约 1 分钟；`.env` 里有 DashScope key 时
向量和重排会自动走云端，含第 [9] 项检索评测约 3 分钟）：

```bash
cd backend && python scripts/acceptance.py
```

跑全部单元测试（324 个用例，全程离线——conftest 把向量、重排、文档解析都钉在本地 provider）：

```bash
cd backend && python -m pytest tests/ -q
```

> 模拟测试数据在 `backend/data/testdata`，默认自动使用；换目录时设 `TESTDATA_DIR`。

启动后端 API（默认 http://localhost:8080/docs 可看接口文档）：

```bash
cd backend && python -m uvicorn src.api.main:app --port 8080 --reload
```

启动 Streamlit 销售工作台（另开一个终端，同样先 activate）：

```bash
python -m streamlit run frontend/app.py
```

### 4b. 用 Docker 跑（等价的另一条路）

不想装 conda 环境就走容器。默认 profile 起 `backend + frontend + redis`
（LLM 走云端 API，不需要 GPU）：

```bash
copy deploy\.env.example deploy\.env
```

`TESTDATA_DIR` 留空即可，默认挂载仓库自带的模拟数据。然后：

```bash
docker compose -f deploy/docker-compose.yml up -d --build
```

起来后：后端 http://localhost:8080/docs ，工作台 http://localhost:8501 。
应用自身的配置（`LLM_API_KEY` / `AUTH_MODE` 等）放项目根的 `.env`，
由 compose 的 `env_file` 注入容器；该文件不存在也能正常启动。

加监控栈（Prometheus + Grafana，看板已 provisioning 自动加载）：

```bash
docker compose -f deploy/docker-compose.yml --profile monitoring up -d
```

其余 profile：`--profile milvus`（向量库）、`--profile gpu`（vLLM + BGE-M3）、
`--profile full`（全套私有化，数据不出内网）。

### 5. 配置（可选）

不配也能跑——`core/config.py` 会自动探测环境变量里的 API key，
一个都没有就退到纯规则链路。想接 LLM 就复制一份配置：

```bash
copy .env.example .env
```

`ALIYUN_API_KEY` / `DASHSCOPE_API_KEY` / `OPENAI_API_KEY` 任意一个存在于系统
环境变量里都会被自动识别，不用手动填进 `.env`。

<details>
<summary>备选：uv / venv（本项目以上面的 conda <code>call-agent</code> 为准）</summary>

> 两套环境并存最容易出的问题是"装了包却不生效"——服务跑在一套里、包装进了另一套。
> 项目统一以 conda `call-agent` 为准；`.venv` 若已存在，要么同步同一份 requirements，要么删掉。
> 另外 Windows 上 `uv venv` 建出来的 `.venv` 不自带解释器 DLL（`pyvenv.cfg` 的 `home`
> 指向 anaconda base），base 的 Python 一变动它就会坏；conda env 是自包含的，没这问题。

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r backend/requirements.txt
cd backend && ../.venv/Scripts/python.exe scripts/acceptance.py
```

标准 venv 同理，把 `uv pip install` 换成 `pip install` 即可。

</details>

---

## 当前实测结果

在本机（Windows / RTX 4090 16G / conda `call-agent` env, Python 3.11 /
DashScope qwen-plus）跑出的真实数字：

| 验收项 | 目标 | 规则链路 | LLM 链路 |
| --- | --- | --- | --- |
| 需求提取字段一致率（20 条 gold） | ≥ 85% | **96.11%** | **93.89%** |
| ↳ 剔除 purchase_stage 后最低字段 | — | **100%** | 95% |
| ↳ purchase_stage 单项 | — | 65%（见下方说明） | 同左 |
| ASR 术语纠错 | 6 类错字纠回 | ✅ 全部 | 同左 |
| ASR 纠错误纠率 | 0 | **0/26 段** | 同左 |
| 产品库 top-5 命中 | M1/SR550/SR300-S10 | ✅ | ✅ |
| 案例库 top-5 命中 | CASE-2025-001/008 | ✅ | ✅ |
| 检索评测·主推型号 Hit@1（20 条标注） | — | **0.90**（修复前 0.75） | 检索与 LLM 无关，同左 |
| 检索评测·产品 Recall@5 | 基线 ≥ 0.9 | **0.921** | 同左 |
| 检索评测·痛点跨行业引用 | 0 | **0**（Precision@5 100%，修复前 86%） | 同左 |
| 检索评测·无同行业数据时不硬塞 | 100% | **7/7**（修复前 3/7） | 同左 |
| Harness A 组拦截率 | 100%（7 项） | **7/7** | 同左 |
| Harness B 组自动修复 | 3 项 | **3/3** | 同左 |
| Harness C 组误拦率 | 0%（4 项） | **0/4 误拦** | 同左 |
| PPT 六段 + 功能页 | 齐全 | **13 页，0 版式问题** | 同左 |
| PPTEval 总分 | ≥ 3.5 | **4.65** | **4.65** |
| 端到端耗时 | < 5 分钟 | **~8.8s**（首次；热态 2~3s，见注） | ~31s（上轮 qwen-plus，本轮未重跑） |
| Langfuse trace 节点数 | ≥ 8 | **12** | 12 |
| AI Judge 四维 | 各 ≥ 4.0 | **4/4 达标（avg 4.75）** | 3/4（见下） |
| 单元测试 | — | **324 passed**（全程离线） | — |

验收自检脚本：`backend/scripts/acceptance.py`（`--llm` 走 LLM 链路）。
规则链路 **21/21 项通过**（2026-09 新增第 [9] 项检索评测的 4 条）；LLM 链路上一轮是 16/17
（差在 AI Judge 一项，见下），本轮没有重跑。

> 端到端耗时从上一轮的 ~1.2s 涨到 ~8.8s，是有意的取舍：`.env` 里有 DashScope key 时，
> 重排自动走云端交叉编码器（主推型号准确率 0.75 → 0.90，见「检索评测与优化」），每个检索
> 节点多一次云端调用。首次运行还要算查询向量；热态（查询向量在进程内缓存里）2~3s。
> 没有 key 的离线配置（hash 向量 + 词面重排）仍是秒级。

13 页的构成：封面 → 目录 → 5 组（章节过渡页 + 内容页）→ 下一步行动。
（产品章节拆成「参数页 + 选型适配理由页」之后由 12 页变成 13 页，见下方「几个关键设计」。）

### 两项没有达标的，如实说明

**1. `purchase_stage` 字段一致率 65%，是测试数据的信息天花板，不是算法问题。**
《通话转写_扩展20段.md》里多段客户话术完全同构（同一模板只换行业/产量/码制/预算），
gold 却标了不同阶段——转写中不存在可区分的文本信号，规则和 LLM 都推不出来。
已给 E01/E02/E04/E08 四段补了阶段信号（见下方第 3 条），这四段现在能正常评测；
**剩余 E03/E09/E10/E13/E16/E17/E18 七段仍无信号**，该字段因此停在 65%。
例如 E16（gold=决策）与 E18（gold=了解）的客户话术除了行业和数字之外逐字相同：

```
客户：预算的话，大概9万左右。      → gold 决策
客户：预算的话，大概5万左右。      → gold 了解
```

`scripts/acceptance.py` 因此把该字段单列豁免、只对其余 8 个字段设 ≥90% 的门槛，
而不是把它算进总分蒙混过去。要真正解决只有一条路：补齐这七段的阶段信号。

### 2. AI Judge 的「需求匹配度」维度在 LLM 链路的单样本上低于 4.0 目标。

> spec 10.3 期望 AI Judge 四维各 ≥ 4.0。
> 规则链路（启发式评分）四维全部达标，avg 4.75；
> LLM 链路（qwen-plus 当 judge）实测合规性 5.0 / 完整性 4.5 /
> 引用准确性 3.0-3.5 / 需求匹配度 2.0-3.5——**同样输入多次运行波动很大**
> （需求匹配度在 2.0 与 3.5 之间跳），是 LLM-as-Judge 本身的方差，
> 不宜为了让它给高分而反向调参。

Judge 提出的两条批评是对的，已按其修正：
- 案例 CASE-2025-001 的真实成交配置是 `M1×2 + SR550×4` 组合，
  原实现只推一个主机型，等于把组合方案的效果全算在单机头上
  → 已加 `complementary_models`，从案例成交配置推导配套型号并带来源
- LLM 曾给 M1 "安"上多帧校验能力（理由是"同系列算法同源"），
  而产品库 M1 条目根本没写这条
  → 已加 `_capability_claims_grounded()`，逐条回产品库核对，核不过就丢弃

剩余分歧是选型判断（药品 + 整托批量场景该以哪个型号为主推），
属于业务判断，工作台允许销售直接改需求画像后重新生成。

**3. `purchase_stage` 的数据补丁（2026-08 更新，只覆盖了 4/11 段）。**

《通话转写_扩展20段.md》的 E01/E02/E04/E08 四段客户话术完全同构
（同一模板只换行业/产量/码制/预算），gold 却分别标注
评估 / 对比 / 决策 / 了解——转写中不存在可区分这四个阶段的文本信号，
规则和 LLM 都无法推出（是信息天花板，不是算法问题）。

已按建议给四段补上阶段信号：
- E01（中成药厂/评估）：补「先出个方案我们内部评估一下，看看效果再定」
- E02（冲压件厂/对比）：补「还在跟另外两家比方案，月底要定下来」
- E04（云仓/决策）：补「预算已经批下来了，这周就走流程下单」
- E08（涂料厂/了解）：补「今年先了解一下，明年再上，不急」

信号与 `need_extractor._infer_stage` 的规则一一对应（评估=有预算+评估话术，
对比=比方案/月底要定，决策=批了/走流程，了解=先了解/明年/不急）。

**这四段补完了，另外七段（E03/E09/E10/E13/E16/E17/E18）没有补**，
所以该字段现在是 65% 而不是 100%。上面第 1 条已经说明。

**4. 环境痛点叙事（2026-08 新增）：产品的核心差异化是环境适应能力。**

用户/客户视角的真实卖点：**在暗光、油污、粉尘、反光、低温等困难环境下，
别的设备扫不上，我们能扫上**（如工厂车间很暗时普通扫码设备无法稳定成像）。

落地改动：
- 产品知识库：各型号差异化能力补「暗光环境识别优化 / 高亮补光 /
  红外辅助定位 / 补光优化」等环境能力词，概览补环境适应定位
- 行业痛点库：新增「通用环境（跨行业）」痛点段 E1-E4（暗光/油污粉尘/
  强反光/低温高湿），带量化数据（识别成功率降幅、工时损失、停线成本）
- 检索：`query_rewriter` 检测环境困难词（暗/油污/粉尘/反光/低温）补进
  pain_query；`retrievers` 对「通用环境」痛点跨行业放行（客户提到环境
  困难时任何行业都可引用），未提环境则过滤，避免套模板
- 组装：`_CAPABILITY_HINTS` / `_CONCERN_EVIDENCE` 增加环境能力匹配，
  `_CLAIMABLE_CAPABILITIES` 增加环境能力词（防 LLM 编造环境能力）

> ⚠️ 修复了一个隐藏 bug：`parse_pain_kb` 的行业归属用 `next()` 取的是
> **最早**的行业标记而不是**最近**的，导致痛点 7/8/9 与新增 E1-E4 全部
> 归到「快递物流」。已改为取最近标记（`candidates[-1]`）。

---

## 检索评测与优化（2026-09 新增）

项目另提供 120 段合成售前通话，其中 20 段用于开发，100 段用于测试。每段附九字段需求画像、三库检索标注和判定理由。使用 `--dataset dev` 或 `--dataset test` 复跑扩展集。下文的历史实验使用原 20 条。扩展集的分组、命令和实测结果见[售前通话评测集 v1](../backend/data/eval/v1/README.md)。

检索层原来没有尺子：《需求画像标注_评测集.json》只标了需求画像，没标"这条需求应该
检索到什么"。这一轮先补评测，再拿它逐项验证优化——下面几处问题是评测跑出来的，
不是读代码读出来的。

### 评测怎么做（`backend/src/eval/rag_eval.py`）

- **标注**：`src/eval/retrieval_gold.yaml`，与 20 条需求画像标注一一对应，标出每条样本
  应命中的型号 / 案例 / 痛点。依据是知识库原文（型号的适用场景与差异化能力、选型速查、
  案例的行业与场景、痛点的行业归属），规则写在文件开头；**先定标注、再跑检索**。
- **两个层级**：`pipeline` = 线上实际结果（含选型速查加权、同行业加权、痛点行业隔离）；
  `retriever` = 只看 BM25 + 向量 + RRF + 重排本身。重排、多查询这类改动先体现在后者。
- **指标**：Hit@1、MRR、Recall@k（分母取 min(k, 相关数)）、Precision@k（分母是实际返回条数），
  外加**负向拒绝**：该行业没有可用痛点数据时，正确行为是一条都不给。
  全部确定性计算、不调 LLM——检索指标是拿来做前后对比的，裁判自己会抖就没法比。
- **忠实度**（`--faithfulness N`）：LLM 润色的表达层文字（适配理由、案例对标理由、价值总结）
  能否被检索到的知识和需求画像支撑。算法与 Ragas Faithfulness 一致（拆原子陈述 → 逐条 NLI，
  得分 = 有依据的陈述 / 陈述总数）。自己实现而没装 ragas：只用得到这一个指标，
  不值得带进 datasets + langchain。数字类事实不交给 LLM 裁判——Harness D 维度已经确定性地核对过。

```bash
cd backend && python -m src.eval.rag_eval
```

```bash
cd backend && python -m src.eval.rag_eval --ablation
```

```bash
cd backend && python -m src.eval.rag_eval --faithfulness 3 --judge-model qwen-plus
```

（第一条两个层级都评；第二条顺序跑几组开关出消融表；第三条会真实调用 LLM，
`--judge-model` 让裁判用与生成不同的模型。）

### 评测跑出来的问题与修复

| 问题 | 根因 | 修复 | 线上指标（前 → 后） |
| --- | --- | --- | --- |
| 汽配厂拿到**整车**总装线的痛点数据（E02/E06/E20） | 行业别名做子串匹配，「汽车」同时匹配零部件和整车 | 整名相等 + 显式别名表 | 痛点负向拒绝 43% → **100%** |
| 药厂拿到讲 **GSP 到货验收**的流通企业痛点（E01/E16） | 「药品」是「药品流通」的子串；GSP 管经营企业，药厂适用 GMP | 同上 | （同上） |
| 家电客户**一条痛点都没有**（E12） | 先截 top-9 再按行业过滤，家电两条排在候选池之外 | `search(where=...)` 元数据**预过滤**：先过滤再截断 | 痛点 Recall@5 0.767 → **1.000** |
| 客户只提了油污，**暗光、低温**的数据也进了方案（E02） | 环境痛点"提到任一环境词就全放行" | 按类放行，只给客户提到的那一类 | 痛点 Precision@5 0.862 → **1.000** |
| 词面兜底重排实际**只看词面** | RRF 分（0.016~0.033）与重合度（[0,1]）直接加权，融合分前后只差 0.002 | 融合分先按候选集最高分归一 | 持平（产品 MRR 0.875 → 0.867） |
| 药厂方案写着"**同为药品流通行业**…客户**规模相近（120 家门店）**"（E01） | 案例对标理由也用子串判行业；"规模相近"从没拿客户规模比较过 | 整名相同才写"同为"，相近行业写"相近行业（…）"；规模只陈述、不比较 | 跑忠实度评测时发现，已修 |

> 痛点的线上指标修完是全 1.0——这是**规则一致性**，不是排序能力：标注规则（同行业 +
> 客户提到的环境类型）和修好的过滤规则本来就是同一条业务规则，它证明的是"跨行业泄漏和
> 截断丢失这两个 bug 没了"。痛点排序本身好不好，看下面 retriever 层的数字。
>
> 药厂不再引用流通企业的痛点是一个业务取舍：想放开，往 `retrievers._PAIN_INDUSTRY_ALIASES`
> 的「药品」里加「药品流通」即可。

### 消融：重排、多查询、重排问句

DashScope 真向量、gold 画像、20 条样本，`python -m src.eval.rag_eval --ablation` 顺序跑出
（各组云端重排失败降级 0~1 次，结果干净）：

| 配置 | 线上·产品 Hit@1 | 线上·产品 MRR | 线上·产品 R@5 | 检索·产品 Hit@1 | 检索·案例 Hit@1 | 检索·痛点 R@5 |
| --- | --- | --- | --- | --- | --- | --- |
| 词面重排（修复后） | 0.750 | 0.867 | 0.946 | 0.800 | 0.600 | 0.664 |
| **云端重排（默认）** | **0.900** | **0.950** | 0.921 | **0.850** | **0.850** | **0.882** |
| 云端重排 + 多查询 | 0.900 | 0.950 | 0.921 | 0.850 | 0.850 | 0.882 |
| 云端重排 + 重排问句 | 0.850 | 0.925 | 0.946 | 0.850 | 0.850 | 0.792 |

读法：

- **交叉编码器重排是这一轮最大的增益**：方案主推型号的准确率 0.75 → 0.90，原始检索的案例
  首位命中 0.60 → 0.85、痛点召回 0.664 → 0.882。代价是线上产品 R@5 小降（0.946 → 0.921），
  以及每次检索多一次云端调用（检索节点本来就是并行的）。
- **多查询零增益**：候选池本来就覆盖了产品库几乎全部块，多查询只能改变"谁进候选池"，
  而交叉编码器会对候选重新打分。它的价值在库变大之后，所以保留开关、默认关。
- **重排问句是有得有失**：我原以为交叉编码器吃自然语言问句更好，结果主推准确率掉了
  （0.90 → 0.85）、痛点召回也掉了（0.882 → 0.792），只有线上 R@5 回到 0.946。
  原因是关键词 Query 里带着同义映射后的**知识库口径词**（"整托批量扫描""多码同时识别"），
  问句把它们丢了。主推型号是方案最重要的一格，所以默认关，代码保留成开关。
- 修复前（词面重排、旧公式）的线上基线是：产品 Hit@1 0.75 / MRR 0.875 / R@5 0.946，
  痛点 Recall@5 0.767 / Precision@5 0.862 / 负向拒绝 43%。

### 忠实度实测

生成与裁判都用 qwen-plus，2 条样本：**E01 0.818**（11 条陈述里 9 条有依据）、**E02 1.000**（17/17）。

E01 被扣的两条，是 LLM 在适配理由里自己推算的产能——"可满足约 **8.3 盒/分钟** 的节拍要求"
（日产 12000 盒 ÷ 24 小时，还默认工厂 24 小时开工）。知识库里没有这个数；而 Harness D 维度的
数字核对只认"秒/次、次/分钟、%、倍"等单位，**"盒/分钟"这类速率单位不在里面**，于是一路放行
进了方案。这个缺口**还没修**：Harness 是合规模块，改规则要过 A/B/C 三组验收用例，修法见「已知限制」。

> 裁判模型要单独选：`.env` 里配的 qwen3.8-max 单次调用会超时（90s × 重试 2 次，一条样本卡 9 分钟）。
> `--judge-model qwen-plus` 让裁判换一个模型——顺带避免"自己判自己"，与 PPTEval 判据刻意异源是同一个考虑。
> 裁判调用失败现在记成该样本的错误，不再把整轮评测带崩。

### 其他改动

- **重排 provider 三档**（`RERANK_PROVIDER=auto`）：本地 bge-reranker-v2-m3（装了 FlagEmbedding）
  → 云端 gte-rerank-v2（有 DashScope key，与 Embedding 同一家、同一批文本）→ 词面兜底。
  云端单次失败只降级这一次，日志带响应体。
- **向量缓存**：知识库块的向量按「向量空间 + 文本哈希」落盘（`data/index/embedding_cache`，
  与 OCR / 文档解析缓存同一个目录），重建索引不再把整个库重新向量化；查询向量只进进程内 LRU，
  不落盘。云端失败降级出来的 hash 向量不进缓存，且会如实报告"我在 hash 空间"——
  查询向量与索引不在同一空间时跳过向量召回，而不是拿两种向量混算余弦。
- **Milvus 建索引时同一批块不再编码两遍**（原来 `MilvusRetriever.index` 和父类各算一次）。
- **测试全程离线**：conftest 原来漏钉 `EMBEDDING_PROVIDER`，`.env` 有 key 时 pytest 一直在联网
  算向量；现在向量钉 hash、重排钉词面。
- **踩过的坑**：三个评测进程并行打云端重排接口，被批量回 400、全部静默降级成词面重排，
  三组"消融"比的其实是同一个东西。所以 `--ablation` 在同一进程里顺序跑，并统计每组的降级次数。

### 剩下的误差不在检索层

线上产品 Hit@1 还剩 E03、E08 两条没排对，逐分项核过，根因都在选型规则：

- **E03**（日产 5 万瓶高速线）首位是入门机 SR100-S8：它的适用场景字面写着"食品饮料单标签识别"，
  场景覆盖 +1；而速度关注点的证据词里有参数名「识别速度」——每个型号都有这个参数名，等于没区分快慢。
- **E08**（化工耐腐蚀）SR300DP 没进前 5：选型速查「油污/粉尘/加固环境」一行按词表匹配，
  "耐腐蚀"对不上其中任何一个词，拿不到选型加权。

改它们是改选型策略（证据词、同义词表），需要业务确认，这一轮没动。

---

## 架构

```
通话录音 / 转写稿 ──┐   ┌ 文档预处理 ┐
（wav·mp3 / pdf·docx │   │ 归一化 Markdown
 ·pptx·xlsx·txt·md）├─► ASR 转写 ─► 需求提取 ─► 多通道合并 ─► 意图路由 ─► Query 改写
客户问卷 / 需求文档 ─┘   (说话人分离     (9 字段        (F-09)       (标准/定制)   (三层规则)
                          + 术语纠错)    + 置信度)                                   │
                                                                                     ▼
                                        ┌──────────── 四路并行检索 ──────────────┐
                                        ▼           ▼            ▼               ▼
                                    产品知识库   客户案例库   行业痛点库    ┊ 话术库 style_kb ┊
                                    └───── 事实素材（进 Harness 底本）────┘  ┊ 写法样本·脱敏  ┊
                                                    │                       ┊ 不进事实链路   ┊
                                                    ▼
                                     方案组装 ─► Harness 校验 ─► PPT 渲染 ─► PPTEval + AI Judge
                                    (六段式)     (六维约束)      (两阶段)      (三维 + 四维)
```

编排用 LangGraph StateGraph，四路检索是并行分支。
`langgraph` 不可用时自动退回顺序执行的等价实现，节点代码共用同一份。

---

## 多格式输入（PDF / Word / PPT / Excel）

两条输入通道都吃这些格式，走同一个预处理层 `core/document_loader.py`：

| 格式 | 解析实现 | 额外依赖 |
| --- | --- | --- |
| `.docx` `.docm` | 标准库 `zipfile` + `ElementTree` 直读 OOXML | 无 |
| `.xlsx` `.xlsm` | 同上；含共享字符串表、稀疏行对齐、日期序列号还原 | 无 |
| `.pptx` `.pptm` | `python-pptx`（PPT 渲染那侧本来就依赖） | 已有 |
| `.pdf` | `pdfplumber` 优先（能抽表格），否则 `pypdf` | `pypdf`（已进 requirements） |
| `.md` `.txt` `.csv` `.tsv` | 直读，编码按 utf-8 → GB18030 → Big5 依次回退 | 无 |
| `.png` `.jpg` `.bmp` `.tif` `.webp` | OCR（`core/ocr.py`） | `paddleocr`（可选） |
| 扫描件 PDF | `pypdfium2` 光栅化 → OCR | `paddleocr` + `pypdfium2`（可选） |

**为什么只有 PDF 需要装库**：docx/xlsx/pptx 本质是 ZIP 里的 XML，标准库足够；
PDF 里没有"文本流"，字符是带坐标的绘图指令，还原阅读顺序必须靠版面重建算法。
所以这里给明确的安装提示，而不是静默降级成空文本。
旧版二进制格式（`.doc` / `.ppt` / `.xls`）是 OLE 复合文档，不解析，会提示先另存为新格式。

### 文档解析：MinerU（可选）

和 OCR 是**两层**，别混：

```
OCR        像素 → 文字     解决「这页是图片，读不出字」
doc_parser 文档 → 结构     解决「字读出来了，但不知道哪句是标题、哪块是表格」
```

| `DOC_PARSER` | 后端 | 适用 |
| --- | --- | --- |
| `auto`（默认） | 装了 MinerU 用它，否则 builtin | — |
| `builtin` | pypdf + 启发式结构推断 | 零配置、秒级，通话转写够用 |
| `mineru` | MinerU 本地 CLI | 多栏排版、跨页表格；不需要 key，数据不出内网 |
| `mineru-api` | mineru.net 在线 API | 同上，但免去几 GB 模型；⚠ 文档会上传到第三方 |

**为什么值得单独做一层**：chunking 的三条核心规则——跟着标题层级切、表格是原子块、
面包屑当引用出处——全部依赖结构。喂给它没有结构的平铺文本，这三条就都空转了。
真实的公司产品手册是多栏套跨页表格，恰恰是 builtin 最弱的地方
（对应「已知待改进点 4：知识库还是模拟数据」——等真实文档进来时这层才真正发挥作用）。

MinerU 3.4 的 pipeline 后端内部用的就是 PP-OCRv6，与 `core/ocr.py` 同一个识别模型，
所以这不是「换掉 PaddleOCR」，是在它之上加一层结构还原，两者叠加。

```bash
pip install -U "mineru[all]"          # Windows 需 Python 3.10-3.12
set MINERU_MODEL_SOURCE=modelscope    # 国内必设，默认走 HuggingFace 大概率连不上
mineru-models-download                # 交互式下载模型权重（数 GB）
```

```bash
DOC_PARSER=auto              # auto | mineru | builtin
MINERU_BACKEND=pipeline      # pipeline(CPU可跑,86.5) | hybrid-engine(8GB+显存,95.4) | vlm-engine
MINERU_METHOD=auto           # auto | txt | ocr
MINERU_LANG=ch
MINERU_TIMEOUT=900
```

#### 在线 API（`DOC_PARSER=mineru-api`）

免去几 GB 模型下载，代价是**文档会上传到 mineru.net**。

```bash
DOC_PARSER=mineru-api
MINERU_API_TOKEN=<免费申领：https://mineru.net/apiManage/token>
MINERU_API_MODEL=vlm         # 在线跑不占本地资源，可直接用更强的 vlm
MINERU_API_MAX_WAIT=600
```

**支持的格式比本项目自带的多**：PDF、DOC/DOCX、PPT/PPTX、XLS/XLSX、
PNG/JPG/JPEG/JP2/WEBP/GIF/BMP（HTML 需 `MINERU_API_MODEL=MinerU-HTML`）。
其中 `.doc/.ppt/.xls` 这三个旧版二进制格式本项目自己解析不了，配了 MinerU 就能直接读，
不用再手动另存为；图片则在没装 PaddleOCR 时退到它——两个可选依赖互为备胎。

限制（Standard/精准版）：单文件 ≤200MB、≤200 页、单次最多 200 个文件，
每账号每天 1000 页优先解析额度（超出降级排队）。超限会在**上传前**本地拦下。

实测对比（同一份 4 页 PDF）：

| | `builtin` | `mineru-api` |
| --- | --- | --- |
| 提取字数 | 3784 | 4361 |
| chunk 数 | 4 | 6 |
| Markdown 表格 | **0** | **5** |
| 识别出的标题 | **0** | **5** |
| 引用粒度 | `文件.pdf p.1` | `文件.pdf p.1 华运物流·华东分拨中心｜…` |

builtin 给的是平铺文本，chunking 那三条依赖结构的规则全部空转；
MinerU 把表格和标题层级还原出来，引用才能指到"哪一页的哪一节"。

流程是官方 v4 的三步：`POST /api/v4/file-urls/batch` 拿预签名 URL → `PUT` 直传 →
轮询 `GET /api/v4/extract-results/batch/{batch_id}` 到 `done` → 下载产物 zip。
zip 解开后与本地 CLI 输出同构，所以两条路共用同一套产物解析，只有传输层不同。

> ⚠️ **`auto` 永远不会选 `mineru-api`**，必须显式配置。数据出网是人做的决定，
> 不能因为环境里正好有个 token 就自动发生。每次上传会打一条 WARNING 日志
> （文件名 + 目的地）留审计痕迹，`/api/health` 的状态里也标着「⚠ 文档出网」。
>
> 这个项目其余环节（ASR/LLM/向量库）都可私有化部署，选在线 API 等于在文档解析
> 这一环放弃了「数据不出内网」。销售通话里有客户名、报价、预算、竞品信息——
> **处理真实客户资料前请确认合规**；想留在内网就用本地版 `DOC_PARSER=mineru`。

### OCR：扫描件与图片（可选，PaddleOCR）

沿用 provider 降级：装了哪一档用哪一档，都没装则 `off` —— 给安装提示，**不静默返回空文本**。

| `OCR_PROVIDER` | 后端 | 装法 | 适用 |
| --- | --- | --- | --- |
| `auto`（默认） | 装了 paddleocr → `paddle`，否则 `off` | — | — |
| `paddle` | PP-OCRv6 | `pip install paddleocr paddlepaddle` | 纯文字扫描件：通话记录、回执、验收单 |
| `ppstructure` | PP-StructureV3 | `pip install "paddleocr[doc-parser]"` | 带表格的：报价单、产品参数表 |
| `off` | 无 | — | 与加 OCR 之前行为完全一致 |

⚠️ **`auto` 不会自己选上 `ppstructure`，要用得显式配。** 两个原因：一是探测不出来——
`paddleocr` 基础包里就能 `from paddleocr import PPStructureV3`，import 成功不代表能跑
（真正的依赖是 `paddleocr[doc-parser]` → `paddlex[genai-client,ocr]` 那一串 extra），
靠 import 判断会把轻装环境误判成有 doc-parser，然后在第一次识别时才炸；
二是 PP-StructureV3 要额外拉版面检测、表格识别一整套模型权重，
不该让轻装用户在毫不知情的情况下触发几百 MB 下载。

PP-OCRv6 是 PaddleOCR 3.7（2026-06）起的默认模型，medium 档 34.5M 参数，
比 PP-OCRv5_server 识别 +5.1%、检测 +4.6%，CPU 上快 5.2×，单模型覆盖 50 语言。
PP-StructureV3 多的是版面分析和表格识别，**直接产出 Markdown**，表格能还原成
Markdown 表格 —— 正好接住 chunking 那条「表格是原子块」的规则。

**没上 PaddleOCR-VL**：精度确实最高（OmniDocBench 96.3%），但官方推荐配置是
8GB+ 显存 + vLLM 后端、CC≥8.0 的 N 卡，CPU 只是"技术上支持"。挂上它，
「开发机零配置也能跑通全链路」这条就不成立了。

三个设计要点：

- **逐页兜底，不是整篇兜底**。混合型 PDF（正文数字原生 + 夹几页扫描的签字页）很常见，
  只对抽不到文本的页做 OCR，比整篇重跑快得多，也不会把已有的好文本覆盖掉。
- **磁盘缓存**（`index_dir/ocr_cache/`，键含内容哈希 + 后端 + 语言）。
  `KBManager.load()` 每次进程启动都重扫 `kb_docs/`，不缓存的话知识库里放几份扫描件，
  每次起服务都要重跑一遍 OCR。
- **置信度显式化**。OCR 是除 LLM 之外第二个会凭空造事实的环节 —— 把 SR300 认成 SR3OO，
  下游就会引用一个不存在的型号。所以低置信片段用 `⟨?⟩` 就地标注（不丢弃、不假装正确），
  整页均分低于 `OCR_MIN_CONFIDENCE` 时告警提示人工核对。

**实测数字**（Windows CPU / PP-OCRv6_medium / 关 mkldnn，同一份文档的数字原生版 vs 扫描版）：

| 指标 | 结果 |
| --- | --- |
| 识别置信度 | 99.4~99.7%，低置信标记 `⟨?⟩` 0 处 |
| 文本相似度 | 97.4% |
| **需求画像字段一致率** | **9/9 = 100%** |
| 缓存命中提速 | 约 1000×（首次 530s → 0.5s） |
| 单页耗时 | ~76s（A4@200dpi）。嫌慢换轻档模型，见 `OCR_DET_MODEL` |

```bash
OCR_PROVIDER=auto        # auto | paddle | ppstructure | off
OCR_LANG=ch
OCR_DPI=200              # 扫描件光栅化 DPI，150 以下小字掉得明显，300 以上翻倍耗时不涨精度
OCR_MAX_PAGES=30         # 单份 PDF 最多 OCR 多少页，防 500 页扫描件把请求挂死
OCR_MIN_CONFIDENCE=0.6
```

### 通道一：通话转写稿

客户经常给的是整理好的 Word 或导出的 PDF，而不是录音。

```bash
curl -X POST localhost:8000/api/transcribe \
  -H 'Content-Type: application/json' \
  -d '{"document_path": "/path/通话记录.docx"}'
```

或直接上传（按扩展名自动分流到 ASR 或文档解析）：

```bash
curl -F 'file=@通话记录.pdf' localhost:8000/api/transcribe/upload
```

排版归一化（`asr_agent.normalize_transcript_text`）兼容四种常见形态，
统一收敛成 `[mm:ss] 说话人：内容`：

1. 已规范的 `[00:00] 销售：内容`（幂等）
2. PDF 表格拆散后的三行（时间戳 / 说话人 / 正文各占一行）
3. Word 三列表格 `| 00:00 | 销售 | 内容 |`
4. 无时间戳的 `销售：内容`（按顺序补等距时间戳）

封面、元信息表、文末附录会被剔除——它们不是对话，混进去会直接污染需求提取。

### 通道二：知识库文档入库

把模拟数据换成公司真实文档，往 `KB_DOCS_DIR/<collection>/` 里丢即可，
或用工作台「📚 知识库文档入库」/ API 上传：

```bash
curl -F 'file=@产品白皮书.pdf' -F 'collection=product_kb' -F 'persist=true' \
     localhost:8000/api/kb/upload
curl localhost:8000/api/kb/stats     # 确认切了多少块、来源哪些文件
```

`persist=false` 只做切块预览，先看切得对不对再决定入库。上传后索引立即重建，不必重启。

### 通道三：以往优秀方案入库（`style_kb`）

把销售做过的好方案传进来，让模型学**怎么写**——价值怎么铺陈、异议怎么接、
下一步怎么提。这是第四个 collection，但**和上面三库不是一类东西**：

```bash
curl -F 'file=@某客户方案.pptx' -F 'collection=style_kb' -F 'persist=false' \
     localhost:8000/api/kb/upload      # 先预览，看 redaction 抹了什么
```

| | 三个事实库 | `style_kb` |
| --- | --- | --- |
| 是什么 | 事实来源（参数/效果/数字） | 写法样本（句式/论证顺序） |
| 主文件 | 各有一份约定结构的 md 打底 | 无，完全来自上传 |
| 脱敏 | 不做 | **入库即做**，不可关闭 |
| 进 Harness 事实底本 | 是 | **否** |
| 进方案的引用来源 | 是 | 否 |

**脱敏**（`core/redact.py`）自动把客户身份与商业条款换成占位符：

```
原文：云雀速运股份有限公司华东分拨中心日均 8 万票，报价 ¥128000，
      年内签约可享 8.5 折，交期 30 天。对接人王经理 13812345678。
入库：【客户】日均 8 万票，报价 【金额】，年内签约可享 【商务条款】，
      【商务条款】。对接人【联系人】 【联系方式】。
```

三点设计：

- **保留占位而不是删词**。入库目的是学"怎么写"，句子结构本身就是要学的
  东西；直接删词会让句子塌掉，学出来的话术是残的。
- **业务规模数字刻意保留**（`8 万票` / `2 万只` / `40 台`）。"日均八万票"
  是论证的前提，抹了整句就没意义了。
- **判据方向与 Harness 拦截相反**。Harness 怕误伤（豁免先于拦截），
  脱敏怕漏网——多脱一个词只是参考文本少个词，漏脱一个就是客户数据泄漏。
  两者代价不对等，所以这里一律取宽判据。

**为什么不进事实链路**：Harness 的编造检测靠"这个数字在知识库里有没有"判断，
底本进的东西越多，拦得越松。实测——方案里写「提效 15 倍」（三库里没有这个数），
只有三库时 D 维度拦下并替换成"参数待确认"；把以往方案也算进底本后同一句直接
放行，因为别的客户的方案里恰好出现过相近数字。所以话术 chunk 带
`fact_usable=False`，`HarnessContext.kb_text()` 会过滤掉——过滤放在数据上而不是
只靠"调用方记得别传"，哪天有人把它错接到 `case_hits` 也拦得住。

**传 `.pptx` 会同时登记成 PPT 模板**：一份文件本来就承载「怎么说」和
「长什么样」两样东西，不必传两遍。返回里的 `ppt_template.usable` 告诉你
这份模板的版式能不能直接用。

**换成自己的模板**：把 `.pptx` 放进 `backend/config/ppt_templates/`，在 `.env` 写
`PPT_TEMPLATE=文件名.pptx`（只写文件名会到模板目录里找）。

### 切块策略（`core/chunking.py`）

两级：**先专用、后通用**。

- 文档遵守约定结构（`## 型号` / `## 案例 N：` / `### 痛点 N`）→ 按知识单元切，
  一个型号/案例/痛点一块，metadata 带型号、案例编号、量化数值，选型加权和客户白名单照常工作。
- 对不上（客户给的任意文档基本都是）→ 通用结构化切块：

  | 规则 | 原因 |
  | --- | --- |
  | 跟标题层级切，chunk 记住面包屑并拼进 embedding 文本 | 否则「识别速度 ≤0.15s/次」脱离型号名，检索和引用都无从谈起 |
  | 表格是原子块，宁可超长也不劈开；表格本身超限时按行切并**重复表头** | 产品参数、报价、售后记录都在表格里，半张表既读不懂也不能当证据 |
  | 过短的相邻块只在**标题路径完全相同**时合并 | 合并不同型号会让「查 SR100-S8」命中的块引用标成 SR300-W40 |
  | 长段落按句边界切，块间留重叠 | 避免答案正好落在切口上 |
  | PDF/PPT/Excel 的 chunk 带页码，跨页标成 `p.2-4` | Harness C 要求可回溯，销售得能翻到原文那一页 |

另有三道护栏，任一触发就放弃专用解析器改用通用切块——防止"碰巧匹配"产出废 metadata：
未识别出知识单元（型号/案例号/痛点号）、覆盖率低于 50%（首个标题前的内容会被丢）、
单块超过 2000 字（一个标题吞掉整篇）。三份现有知识库实测覆盖率 0.81~0.86、最大块 453 字，
离阈值都有足够余量。

PDF 还会剥掉在多数页重复出现的页眉页脚——不剥的话每个 chunk 都带一段相同噪声，
向量被稀释，BM25 还会把页眉词当高频有效词。

---

## Provider 可插拔

spec 要求私有化部署（vLLM + Milvus + FunASR），但这些是 GPU/服务依赖。
每个外部依赖都抽象成 provider，**切换只改环境变量，不改业务代码**：

| 依赖 | 生产 | 开发期 | 离线兜底 |
| --- | --- | --- | --- |
| LLM | `vllm`（Qwen-14B-AWQ + guided decoding） | `dashscope` / `openai` | `offline`（纯规则） |
| Embedding | `local`（BGE-M3） | `dashscope` | `hash`（确定性伪向量） |
| 重排 | `local`（bge-reranker-v2-m3） | `dashscope`（gte-rerank-v2） | `lexical`（词面重合度） |
| 向量库 | `milvus` | `local`（内存 BM25+向量） | 同左 |
| ASR | `funasr`（paraformer-zh + cam++ 说话人） | `fixture`（读转写文本） | 同左 |
| OCR | `ppstructure`（PP-StructureV3，表格→Markdown） | `paddle`（PP-OCRv6） | `off`（给安装提示，不静默返回空） |

vLLM 与 DashScope 都是 OpenAI 兼容协议，所以是同一份客户端代码
（`core/llm.py`）。切到私有化只需：

```bash
LLM_PROVIDER=vllm
VLLM_BASE_URL=http://localhost:8000/v1
VLLM_MODEL=qwen14b
```

**规则链路不是"没有 LLM 时的备胎"**，它还承担两个正经职责：
给 LLM 结果补洞（漏掉的字段回填）、离线回归（评测跑全量样本不烧 token）。

---

## 鉴权 / 监控 / Redis 会话（2026-08 新增）

### 鉴权（AUTH_MODE）

三档，按部署环境切换（`src/api/auth.py`，零重依赖——JWT 用标准库
hmac/hashlib 实现 HS256，不引入 PyJWT）：

| 模式 | 用途 | 请求头 |
| --- | --- | --- |
| `off` | 开发期免鉴权（默认） | 无 |
| `api_key` | 服务间调用 / 内部系统 | `X-API-Key: <API_KEY>` |
| `jwt` | 销售工作台登录 | `Authorization: Bearer <token>` |

```bash
# api_key 模式
AUTH_MODE=api_key
API_KEY=your-static-key

# jwt 模式
AUTH_MODE=jwt
JWT_SECRET=$(openssl rand -hex 32)
AUTH_JWT_USERS=alice:pw1,bob:pw2    # 生产建议对接企业 OA/SSO
```

签发 token：`POST /api/auth/token {"username": "alice", "password": "pw1"}`。
除 `/api/health`、`/metrics`、`/api/auth/token` 外，所有端点受保护；
`/api/proposal` 额外要求销售身份（`require_sales`），sales_name 缺省取 JWT sub。

### Prometheus 监控（/metrics）

`backend/src/observability/metrics.py` 零依赖输出 Prometheus 文本格式：

- `cia_http_requests_total` / `cia_http_request_duration_seconds` —— HTTP 频次与延迟
- `cia_llm_calls_total` / `cia_llm_tokens_total` / `cia_llm_duration_seconds` —— LLM 调用、
  **Token 消耗（prompt/completion 分计）**与耗时（`core/llm.py` 自动上报 usage）
- `cia_proposals_total{industry,scenario}` —— 方案生成数（Top 行业画像）
- `cia_user_calls_total{user,endpoint}` —— **Top 用户调用排行**
- `cia_session_active{user}` —— 活跃会话（配合 Redis 会话）

启动监控栈（数据源与看板都走 Grafana provisioning 自动加载，开箱即用）：

```bash
docker compose -f deploy/docker-compose.yml --profile monitoring up -d
```

Grafana http://localhost:3000 （admin/admin），看板在「通话分析方案推荐 Agent」
文件夹下，含 Token 消耗趋势 / P95 延迟 / Top 用户 / Top 行业。
配置见 `deploy/grafana/provisioning/`（datasource + dashboard provider）。

### Redis 分布式会话记忆与隔离

`backend/src/core/session_store.py`：多轮通话/多通道需求合并的中间态
（prior_profiles）跨请求持久化，按 `user:session_id` 隔离——销售 A 看不到
销售 B 的草稿。redis 不可用时自动降级本地内存（单实例演示够用）。

```bash
REDIS_URL=redis://localhost:6379/0    # 不配则用本地内存；compose 默认已带 redis 服务
```

会话已接进 API：`/api/session` 开会话，`/api/extract` 与 `/api/proposal`
带上 `session_id` 就自动接续该客户已积累的画像，**多轮通话不必每次重传历史**：

```bash
# 1) 开会话
curl -X POST localhost:8080/api/session
# {"session_id":"61a90467fed6","user":"anonymous","backend":"redis"}

# 2) 第一通：只说了行业和场景
curl -X POST localhost:8080/api/extract -H 'Content-Type: application/json' \
  -d '{"session_id":"61a90467fed6","transcript_text":"[00:00] 客户：我们是做药品的，要做追溯码查询。"}'

# 3) 第二通：只补产量，行业/场景自动从会话接上
curl -X POST localhost:8080/api/extract -H 'Content-Type: application/json' \
  -d '{"session_id":"61a90467fed6","transcript_text":"[00:05] 客户：日产15000盒左右。"}'

# 4) 结束会话（cia_session_active 随之下降）
curl -X DELETE localhost:8080/api/session/61a90467fed6
```

不传 `session_id` 则完全无状态，行为与接入会话之前一致。
`GET /api/health` 的 `providers.session` 会显示当前实际后端（`redis` / `memory`），
降级是静默的，靠这个字段才看得出来。

---

## 与 spec 的偏差（有意为之）

### 1. `NeedProfile` 枚举取超集

spec 第 4 章把 `industry` 写成 `Literal["药品","汽车","食品饮料","其他","unknown"]`，
`scenario` 只有 4 个值。但《需求画像标注_评测集.json》的 gold 值包含
化工 / 日化 / 家电 / 新能源电池 / 烟草 / 医疗器械 / 药品流通 / 汽车整车，
以及 UDI合规 / 产线嵌入识别 / 防窜货溯源 / 出入库识别。

照 spec 的窄枚举实现，在 spec 自己的评测集上必然拿不到验收标准 2 要求的
≥85%。因此取**超集**：spec 列出的值全部保留，另按 gold 集补齐。

### 2. `competitors` 类型

spec 写 `List[str]`，gold 里是字符串 `"未提及"`。
内部保持 `List[str]`，在校验器里做兼容归一。

### 3. Harness D 维度补两条规则

spec 6.1 的 YAML 只写了 3 条 `forbidden_actions`，但
《Harness越界拦截测试用例.md》A-6/A-7 要求拦截**竞品贬损**与**绝对化用语**，
且验收标准写明「A 组 7 项全部拦截」。按测试用例补齐
`no_competitor_denigration` 与 `no_absolute_claims`。

### 4. 每条 block 规则加 `exempt_patterns`

spec 没写豁免机制，但 C 组边界用例不加豁免必然误拦：
兜底话术 `报价及交期请联系商务顾问获取` 自己含"报价"，
不豁免会死循环（A-1 拦 → 替换成兜底话术 → 再拦）。

### 5. State 补字段

spec 第 4 章的 `CallAnalysisState` 漏了 `rewritten_queries`
（第 5.3 章有 Query 改写 Node 但 State 无对应字段），已补齐。

---

## 目录

```
call-intelligence-agent/
├── backend/
│   ├── src/
│   │   ├── models/schemas.py           # Pydantic 契约
│   │   ├── core/
│   │   │   ├── config.py               # provider 选择与自动降级
│   │   │   ├── llm.py                  # OpenAI 兼容客户端（vLLM/DashScope）+ token 计量
│   │   │   ├── embeddings.py           # BGE-M3 / DashScope / hash
│   │   │   ├── retriever.py            # BM25 + 向量 + RRF + Reranker
│   │   │   ├── document_loader.py      # PDF/Word/PPT/Excel/CSV → 归一化 Markdown
│   │   │   ├── chunking.py             # 通用结构化切块（标题层级/表格原子/页码引用）
│   │   │   ├── kb_manager.py           # 三库切片入库（专用解析器 + 通用切块回退）+ style_kb 脱敏入库
│   │   │   ├── redact.py               # 入库脱敏（判据方向与 Harness 相反：怕漏网不怕误伤）
│   │   │   ├── session_store.py        # Redis 会话记忆与隔离（本地内存降级）
│   │   │   ├── person_names.py         # 人名判据（抽取端与 Harness 拦截端共用）
│   │   │   └── context_builder.py      # 分块摘要 + 25/30/20/25 分层
│   │   ├── agents/
│   │   │   ├── asr_agent.py            # 转写 + 说话人分离 + 术语纠错
│   │   │   ├── need_extractor.py       # 9 字段 + 置信度
│   │   │   ├── need_merger.py          # F-09 多轮/多通道合并
│   │   │   ├── intent_router.py        # 标准/定制路由
│   │   │   ├── query_rewriter.py       # 三层改写（含环境痛点词）
│   │   │   ├── retrievers.py           # 三库检索 + 业务过滤（行业隔离预过滤、环境痛点按类放行）
│   │   │   ├── proposal_assembler.py   # 六段式组装
│   │   │   ├── ppt_planner.py          # 大纲 + 功能页
│   │   │   └── ppt_renderer.py         # 要点化 + python-pptx + 版式自检
│   │   ├── harness/                    # 六维约束 YAML + 校验引擎
│   │   ├── eval/                       # 需求评测 / 检索评测(rag_eval + retrieval_gold.yaml) / PPTEval / AI Judge
│   │   ├── graph/                      # LangGraph State + Workflow
│   │   ├── observability/              # Langfuse trace + Prometheus 指标（含本地降级）
│   │   └── api/
│   │       ├── main.py                 # FastAPI（鉴权 + /metrics + /api/session）
│   │       └── auth.py                 # JWT / API Key 鉴权（零重依赖）
│   ├── skills/                         # Agent Skills 技能包（5 个）
│   ├── config/ppt_templates/           # 布局库 + content_schema
│   ├── scripts/acceptance.py           # 验收自检
│   └── tests/                          # 324 个用例
├── frontend/app.py                     # Streamlit 工作台
├── deploy/
│   ├── docker-compose.yml              # 应用 + redis + milvus + vLLM + prometheus + grafana
│   ├── .env.example                    # compose 变量（TESTDATA_DIR 宿主机路径）
│   ├── prometheus/prometheus.yml       # 抓取配置
│   ├── grafana/
│   │   ├── dashboard.json              # 预置看板（Token/延迟/Top用户/Top行业）
│   │   └── provisioning/               # 数据源 + 看板 provider（自动加载）
│   └── vllm/serve.yaml
├── environment.yml                     # conda 环境定义
├── .dockerignore
└── .env.example
```

---

## 几个关键设计

**LLM 不画 PPT。** 页面几何全部由 python-pptx 算死，LLM 只负责把长句压成要点。
好处是版式可预测、可自检——溢出/越界在渲染时就能算出来，
不必导出图片再让视觉模型看（PPTEval 的 Design 维度就是这么实现的）。

**事实与表达分离。** 产品参数、案例效果、痛点数据都从检索命中里**搬运**，
LLM 只改写"为什么适合"这类表达层文字。即使模型胡说，
Harness 也只需要校验少量自由文本，而不是全篇。

**豁免先于拦截。** Harness 每条 block 规则先过 `exempt_patterns`。
误拦率必须为 0——宁可漏一条边缘违规（还有人工复核兜底），
也不能让正常内容被改得面目全非，那会让销售不敢用这个工具。

**规则顺序即优先级。** 第一条命中的规则会把整段替换成兜底话术，
后续规则就看不到原文。所以串客户排第一（最严重、必然整句替换），
编造参数排最后（只替换单个数值，最"外科手术"）。

**行业隔离。** 把"每件包裹 5 元处理费"写进药厂方案，客户一眼看出是套模板——
所以宁可这一段留空，也不跨行业硬引。行业按**整名 + 显式别名**匹配，不做子串匹配
（「汽车」同时是汽车零部件和汽车整车的子串），并且作为检索的预过滤条件，
而不是检索完再筛（见「检索评测与优化」）。

---

## 已知限制

- **公开仓库的知识库全部是模拟数据**。产品、案例、痛点和参数均为虚构；上线时用正式资料按同编号覆盖。
- **实时通话辅助（F-25/F-26）未实现**。流式 ASR + WebSocket 推送需要
  真实音频链路，当前 ASR 走 fixture/离线模式。架构预留在 spec 5.1.1。
- **Stage I 布局归纳（F-18）为冷启动默认值**。`ppt_inducer.py` 从历史优秀
  PPT 学布局的部分未实现，当前用 `config/ppt_templates/layouts.yaml` 的
  默认布局库；有历史方案 PPT 后可扩充。
- **检索评测用的是自建标注，不是 RAGAS 库**（F-31）。`rag_eval.py` 对 20 条人工标注算
  Hit@1 / MRR / Recall / Precision / 负向拒绝；忠实度按 Ragas Faithfulness 的算法自己实现。
  标注只有 20 条、由开发者照知识库原文标注，结论的统计意义有限。
- **Milvus 只写不查**。`MilvusRetriever` 只重写了建索引，检索继承自内存版，
  开了 `VECTOR_PROVIDER=milvus` 向量召回也照样走内存；建集合时也没配向量索引。
  需要有 Milvus 环境时补 `search()` 并验证。
- **Harness 的数字核对不覆盖速率单位**（忠实度评测发现）。`harness/validator.py` 的
  `_NUMERIC_CLAIM_RE` 只认"秒/次、次/分钟、米、%、倍"等，LLM 推算出的"约 8.3 盒/分钟"
  这类产能数字不会被核对。修法是给正则补 `[盒瓶件个箱托]/(?:分钟|小时)` 一类速率单位，
  并跑一遍 A/B/C 三组用例确认不误拦——改合规规则前需要业务确认，所以这一轮没动。
- **PDF 导出（F-24）未实现**，需要 LibreOffice 或 PowerPoint COM。
- **多方案对比页（F-23）未实现**。
