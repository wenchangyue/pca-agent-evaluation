# Registry

- `datasets/`：队列身份、疾病阶段、样本类型、治疗背景、终点、许可和下载方式；
- `tools/`：工具用途、版本、许可、输入输出和已知限制。
- `research_playbooks/`：把模糊科研问题拆成候选研究轴和科学子问题。
- `experimental_models/`：细胞系、类器官、鼠和患者来源模型的官方发现入口、适用范围与限制；条目不是可分析数据。
- `translation/`：跨物种证据的参考政策与结论上限；当前不构成生产 Capability 或 Runtime 权限。
- `method_materials/`：官方评价方法的运行时获取、许可和哈希绑定。
- `appraisal_targets/`：方法特异的 result profile 与 causal target 合同。
- `domain_appraisal/`：方法特异的 domain、variant、题号、code、页码和官方材料哈希合同。

本目录保存元数据和 manifest。每项资源或工具按科研价值选择随包、默认安装、按需获取、远程 API 或用户提供。实验模型目录不能代替 accession/release 核实或 `DatasetPassport`。详细规格见 `docs/specs/RESOURCE_TOOL_REGISTRY.md`、`docs/specs/RESEARCH_DECOMPOSITION_LIBRARY.md` 和 `archive/docs_cleanup_2026-10-31/docs/specs/EXPERIMENTAL_MODEL_AND_CROSS_SPECIES_M0_PLAN.md`。
