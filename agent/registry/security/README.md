# Security Policy Registry

本目录只保存可审计的安全策略参考资料，不保存密钥、token、session、身份断言或已激活部署配置。

`identity_assurance_policy_profiles.json` 列出四种部署模式的参考最低要求。所有 profile 均为
`REFERENCE_ONLY_NOT_ACTIVE`；默认策略是 `NOT_CONFIGURED`，不能授权 materialization。

Selection proposal/check 不写入 Registry，也不由当前 caller/LLM 入口持久化。Read-only preview 只能引用本目录的
current Catalog，不能修改 profile、保存 active policy 或把 caller/LLM 输入升级为 operator decision。

`identity_adapter_descriptors.json` 保存 adapter 的版本化描述、适用 profile、trust boundary 和必需检查。
`identity_adapter_verification_records/` 独立保存验证状态与证据引用。当前 macOS adapter 只允许开发和验证，尚不能执行或
生成 verified assertion。Descriptor 与 verification record 都不保存认证 session、nonce、密码、Touch ID 数据或 active
配置。Descriptor 固定 record 文件 hash；record 反向绑定 descriptor identity 和 assertion contract。当前 Runtime 会核验
review/evidence Artifact，但 assertion verifier 尚未实现，因此任何 `VERIFIED` Registry 状态仍会失败关闭。
