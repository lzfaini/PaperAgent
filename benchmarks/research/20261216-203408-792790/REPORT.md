# 比较 Self-RAG 和 Toolformer 如何学习在生成过程中使用外部信息？

## 研究摘要

Self-RAG 通过生成包含检索和批判功能的反射令牌，在生成过程中动态决定是否需要外部信息并自我评估质量；Toolformer 则采用自监督方式学习何时调用 API、传递参数并将结果整合进后续 token 预测。 [1] [2]

## 跨论文比较

Self-RAG 采用反射令牌机制在生成过程中动态决定是否需要检索及评估质量，而 Toolformer 则通过自监督方式学习何时调用 API、传递参数并将结果整合进后续 token 预测。 [1] [2]

## 论文发现

**Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection**

与使用控制令牌指导语言模型生成的先前工作不同，Self-RAG 使用反射令牌来决定检索需求并自我评估生成质量。 [1]

**Toolformer: Language Models Can Teach Themselves to Use Tools**

Toolformer 通过自监督方式训练，无需特定提示或任务特定的示例即可学习何时调用 API、调用哪些参数以及如何将结果整合到未来的 token 预测中。 [2]

## 原文摘录

[1] selfrag:0004:6b66557d0f52 · Introduction

> This work introduces Self-Reflective Retrieval-augmented Generation (SELF-RAG) to improve an LLM’s generation quality, including its factual accuracy without hurting its versatility, via on-demand retrieval and self-reflection. We train an arbitrary LM in an end-to-end manner to learn to reflect on its own generation process given a task input by generating both task output and intermittent special tokens (i.e., reflection tokens). Reflection tokens are categorized into retrieval and critique tokens to indicate the need for retrieval and its generation quality respectively (Figure 1 right). In particular, given an input prompt and preceding generations, SELF-RAG first determines if augmenting the continued generation with retrieved passages would be helpful.

[2] toolformer:0001:3c577cb0e159 · Abstract

> Abstract Language models (LMs) exhibit remarkable abilities to solve new tasks from just a few examples or textual instructions, especially at scale. They also, paradoxically, struggle with basic functionality, such as arithmetic or factual lookup, where much simpler and smaller specialized models excel. In this paper, we show that LMs can teach themselves to use external tools via simple APIs and achieve the best of both worlds. We introduce Toolformer, a model trained to decide which APIs to call, when to call them, what arguments to pass, and how to best incorporate the results into future token prediction. This is done in a self-supervised way, requiring nothing more than a handful of demonstrations for each API.

引用审核通过 4/4 条。范围仅限本地论文库。
> 历史失败样例。人工复核发现两条单篇结论超出所选原文，尤其是 Toolformer 仍需要每个 API 的少量示例。请勿引用本轮结论。
