# Experimental Model Resource Registry

本目录只保存实验模型资源的机器可读说明，不保存表达矩阵、测序文件、模型库存或患者资料。

- `DISCOVERY_CATALOG` 只表示可以从这里寻找候选模型或 accession；
- 每个条目的 `analysis_ready` 固定为 `false`；
- 具体数据在使用前仍须核实 accession、release、文件 hash、许可、实验单位和生物学重复；
- 公共数据下载或分析仍须通过与用途匹配的 `DatasetPassport`；
- 人体、鼠、细胞系、类器官和移植模型必须分别分析，不能直接合并成一个队列；
- 目录元数据不能支持患者预后、临床疗效或临床效用结论。

格式由 `schemas/experimental_model_resource.schema.json` 约束。首批条目只覆盖官方发现入口，不是完整的前列腺癌 accession 清单。
