# Appraisal Target Contracts

本目录保存 E2c1 的版本化 target contract。它们把某个正式方法需要先明确的
评价对象映射成项目字段，不保存或改写官方 signalling questions、算法和
judgement 规则。

每个 contract 同时绑定：

- `method_id` 与 `method_version`；
- 已核实官方文件的 SHA-256；
- result profile 与 causal-effect target 字段；
- 进入研究者确认前必须完整的字段；
- 官方来源和许可边界。

官方材料的 SHA-256 改变后，旧 contract 不能继续运行。维护者需要重新核实，
并按不可变版本规则新增 contract 版本。
