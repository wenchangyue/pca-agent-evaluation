# Translation Policy Registry

本目录保存跨模型和跨物种解释的版本化政策，不保存数据，也不提供生产执行权限。

`cross_species_translation_v1.json` 当前为 `REFERENCE_ONLY`：

- 不注册 Capability；
- 不暴露 CLI 或 MCP；
- 不解析原始实验或自动解决 orthology；
- 不批准 ResearchPlanGraph、WorkNode、ClaimLedger 或 ResearchReport；
- 不允许患者预后、临床疗效或临床效用结论。

任何未来 Runtime 接入必须把输入事实绑定到经过审阅的上游 Artifact，并另行完成计划、测试和审核。
