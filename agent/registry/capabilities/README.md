# Capability Registry

`classes.json` 是 Research Playbook 可以引用的能力类别目录。每个类别是否已有真实实现，用 `implementation_status` 明确标记。

同目录下其他 JSON 文件表示具体 Capability。只有同时具备 adapter 或 workflow、validator 和测试证据的条目，才能标为 `AVAILABLE` 或 `EXPERIMENTAL`。只有说明、没有可运行实现的类别保持 `NO_REGISTERED_IMPLEMENTATION`，不能生成执行计划。

当前 Registry `v0.25.0` 有68个类别：48个来自9个 Research Playbook，20个是
pipeline-internal。生产 Registry 有26个 `EXPERIMENTAL` Descriptor，对应25个
唯一 `capability_id`。E2k 从一份完整性通过、研究者批准且仍绑定最新 ledger 的
E2j `PARTIAL` 报告中选择精确文献与分析 statement content units，保留 scope、
选中 blocks 的全部限制、analysis boundary、冲突与 provenance。它把来源陈述、
Agent-derived association-level inference 和未验证 hypothesis 分开，经独立复核与
研究者确认后，在一个 ledger 版本中原子追加 `INFERENCE` 与 `HYPOTHESIS`。摘要、
结论、因果或临床主张以及 ResearchTask 完成仍未开放。E2l 只把最新 ledger 中同一
pair 的 ACTIVE `INFERENCE` 与 `HYPOTHESIS` 在唯一 E2k provenance 通过后精确复制
为固定报告区块；它不改写 inference、不把 hypothesis 当作已验证结果，也不生成整篇
报告。E2m 证明 E2k ledger 是 E2j source ledger 原子追加该 pair 后的相邻版本，再把
原样 E2j evidence/analysis backbone 与原样 E2l block 组合成一个 `PARTIAL` 报告。
摘要、Discussion、结论、因果、临床、hypothesis validation、ResearchPlan alignment
和 ResearchTask completion 仍未开放。
lifelines verifier 只能按需交叉复核一个已批准的 R survival 结果。Retriever 对尚
无实现的 Playbook 能力继续如实返回 capability gap。

`registry/capability_policies/selection.json` 为需要任务级限制的 exact Capability
version 保存实体、节点问题和上下文适用性规则。Retriever 先检查 Descriptor 的 subject/
question type，再检查该版本的 policy；不适用的实现只进入可审计 rejection，不能成为 Plan
候选。Policy Registry 的 catalog version 必须与 `classes.json` 相同，检索结果同时绑定其
canonical JSON SHA-256。

同一个 `(capability_id, version)` 发布后视为 immutable。更改 adapter、workflow、validator、prompt contract 或输入输出语义时新增版本，并在 `CHANGELOG.md` 记录；不能静默覆盖。
