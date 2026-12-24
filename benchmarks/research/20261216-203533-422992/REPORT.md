# 比较 Self-RAG 和 Toolformer 如何学习在生成过程中使用外部信息？

## 研究摘要

证据审核未通过，已省略该结论。

## 跨论文比较

Self-RAG 通过生成包含检索和批判需求的特殊标记来在生成过程中进行自我反思以决定是否需要外部信息，而 Toolformer 则利用自监督机制学习何时及如何使用工具，无需依赖针对特定任务定制的提示示例。 [1] [2]

## 论文发现

**Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection**

SELF-RAG learns to reflect on its own generation process by generating both task output and intermittent special tokens (i.e., reflection tokens), which are categorized into retrieval and critique tokens to indicate the need for retrieval and its generation quality respectively. [1]

**Toolformer: Language Models Can Teach Themselves to Use Tools**

与需要特定提示来展示工具使用示例的方法不同，Toolformer 的自监督性质使其能够在无需针对特定任务定制提示的情况下学习何时以及如何使用工具。 [2]

## 原文摘录

[1] selfrag:0004:6b66557d0f52 · Introduction

> This work introduces Self-Reflective Retrieval-augmented Generation (SELF-RAG) to improve an LLM’s generation quality, including its factual accuracy without hurting its versatility, via on-demand retrieval and self-reflection. We train an arbitrary LM in an end-to-end manner to learn to reflect on its own generation process given a task input by generating both task output and intermittent special tokens (i.e., reflection tokens). Reflection tokens are categorized into retrieval and critique tokens to indicate the need for retrieval and its generation quality respectively (Figure 1 right). In particular, given an input prompt and preceding generations, SELF-RAG first determines if augmenting the continued generation with retrieved passages would be helpful.

[2] toolformer:0043:4ab4ea7d9918 · Related Work

> The way these models learn to use tools can roughly be divided into two approaches: Either they rely on large amounts of human supervision (Komeili et al., 2022; Nakano et al., 2021; Thoppilan et al., 2022) or they work by prompting the language model in a few-shot setup tailored towards a specific task where it is known a priori which tools needs to be used (Gao et al., 2022; Lazaridou et al., 2022; Yao et al., 2022). In contrast, the self-supervised nature of Toolformer enables it to learn how and when to use tools without requiring a specific prompt that shows task-specific examples of how a tool could be used. Perhaps most closely related to our work is TALM (Parisi et al., 2022), an approach that uses a similar self-supervised objective for teaching a model to

引用审核通过 3/4 条。范围仅限本地论文库。
