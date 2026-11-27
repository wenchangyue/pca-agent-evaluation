# Research Playbooks

本目录保存机器可读的科研问题拆解 playbook。

- 当前版本：`v0.2 / EXPERIMENTAL`
- 规格：`docs/specs/RESEARCH_DECOMPOSITION_LIBRARY.md`
- 格式：JSON；
- 当前条目：10个；
- Runtime：`src/pca_research_agent/decomposition/playbooks.py`。

这些条目只生成候选科学子问题，不提供预先写好的答案。`candidate_capability_classes` 只表示可能需要的能力，不表示项目已经实现这些能力。

当前条目覆盖单基因、多基因、通路、NEPC、治疗耐药、生物标志物、细胞与微环境、开放问题、指定数据集，以及实验模型/跨物种证据。实验模型 playbook 的候选能力全部保持 `NO_REGISTERED_IMPLEMENTATION`，只能生成候选科学问题。全部条目仍需真实任务和专家审查。
