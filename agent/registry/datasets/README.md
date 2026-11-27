# Dataset Registry

本目录主要保存机器可读的数据说明书和 manifest。只有高价值、许可允许、有明确版本且适合随包维护的参考数据才可进入 `CORE_BUNDLED`；其他数据按需获取、远程调用或由用户提供。

每个条目必须描述数据身份、前列腺癌语境、样本与治疗背景、临床终点、数据模态、许可、使用边界、本地发现和按需获取方法。详细字段见 `docs/specs/RESOURCE_TOOL_REGISTRY.md`。

候选数据库只有经过官方页面或原始论文核实后才能成为正式条目；未核实字段写 `UNKNOWN`。

## Planning catalog

Five biological entries currently carry the `catalog` block consumed by
`decomposition/data_catalog.py`: TCGA PRAD, SU2C/PCF 2019, GSE278936 (spatial),
GSE141445 (single-cell) and GSE202755 (cell line). PubMed remains bibliographic,
not a biological cohort. Metadata/source snapshots are linked from each entry.

Use `find_data_resources` or unified intake for offline selection. Supply an explicit
local release/path inventory to prefer reusable files; matching is not hash validation
or admission. UNKNOWN access/license/endpoint fields must not be guessed.
See [acceptance and refresh procedure](../../docs/validation/SECTION_4_ACCEPTANCE.md).
