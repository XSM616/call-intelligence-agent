# Skill: ppt_rendering（方案 PPT 渲染）

> Agent Skill 封装（spec 5.7）。借鉴 PPTAgent（arXiv:2501.03936）的"分析→生成"
> 两阶段架构，区别在于本项目从**公司历史优秀方案 PPT** 学布局，模板与销售场景强绑定。

## 铁律

**LLM 不画 PPT。**

LLM 只参与"把长句压成要点"。页面几何（位置、尺寸、字号、换行）全部由
`ppt_renderer.py` 用 python-pptx 算死。这样版式可预测、可自检——
溢出和越界在渲染时就能算出来，不必导出图片再让视觉模型看。

## 两阶段

### Stage I：参考学习（离线，模板库构建时跑一次）

1. 采集销售确认"效果好"的历史方案 PPT
2. 解析每页布局 → 归纳布局类型（封面/目录/章节过渡/内容页/结尾页）
3. 每个布局类型提炼 `content_schema`：该页放哪些字段、几个要点、每项字数上限
4. 产出 `layouts.yaml` + 模板 .pptx

> 冷启动（还没有历史方案时）：直接用 `config/ppt_templates/layouts.yaml`
> 里的默认布局库，后续随优秀方案持续扩充。

### Stage II：生成（在线，每次方案生成跑）

1. **planner** 排大纲：六段式 → 逐页 purpose + section，自动插功能页
2. **大纲校验**：每页 purpose 必须能在方案内容里找到素材（check_retrieve），
   找不到就剔除该页——宁可少一页，不要渲染出一页空白
3. **content_organizer**：按 `content_schema` 的条数/字数上限要点化。
   **只做截断压缩，不改写事实文本**——改写会让 Harness 已校验过的引用失效
4. **layout_selector**：按内容特征选布局（纯文本 → bullets，字段类 → key_value，
   对比类 → table）
5. **渲染 + 自检**：python-pptx 落盘，同时算溢出/越界/空白页

## 功能页自动插入规则

| 位置 | 页型 | 内容 |
| --- | --- | --- |
| 首页 | cover | 客户名 / 方案标题 / 销售 / 日期 |
| 第 2 页 | toc | 六段式章节列表 |
| 每章前 | section_transition | 章节号 + 章节标题 |
| 末页 | ending | 下一步行动 + 致谢 |

悬空过渡页（后面没有内容页）会被自动剔除。

## 每页必须带「内容依据」

页脚固定渲染来源标注，满足 F-15 与 Harness C 维度 `citation_required`。
没有来源的页会被记一条 `empty` 设计问题，直接影响 PPTEval 的 Design 分。

## 配套资源

- `../../config/ppt_templates/layouts.yaml` — 布局类型库 + content_schema + 视觉规范
- `../../config/ppt_templates/slides/` — 模板 .pptx（Stage I 产出，可空）
