# Method Registry

本目录保存正式证据评价方法的版本化元数据。它回答“这类 study/result 当前
应按哪个方法框架评价”，不负责执行方法，也不保存最终 judgement。

当前规则：

- `routes.json` 必须覆盖全部 E2a appraisal route，且每条 route 只出现一次；
- active route 必须绑定同目录内真实存在、route 一致的 Method Descriptor；
- unresolved route 不能伪装成 active method；
- Descriptor 只保存方法身份、官方版本、来源、许可、适用设计和使用边界；
- 不复制 signalling questions、完整量表、Excel 模板或受许可限制的内容；
- `tool_content_bundled = false`；
- `automated_final_judgement_allowed = false`；
- 每次 E2b 运行保存完整 immutable Registry snapshot，旧运行不随本目录更新而
  改变。

正式 risk-of-bias 或 applicability judgement 属于 E2c。GRADE 和
body-of-evidence synthesis 属于 E2d。
