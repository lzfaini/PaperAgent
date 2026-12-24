# 比较 Self-RAG 和 Toolformer 如何学习在生成过程中使用外部信息？

## 研究摘要

Self-RAG 通过生成特殊反思标记来学习按需检索信息并进行自我批判，而 Toolformer 则通过自监督方式训练模型自行决定何时调用外部 API、传递参数及整合结果。 [1] [2]

## 跨论文比较

Self-RAG 通过生成任务输出和间歇性反思标记来端到端地学习在生成过程中根据需求检索信息并进行自我批判，而 Toolformer 则通过自监督方式训练模型自行决定何时调用外部 API、传递参数以及如何将结果整合到未来的 token 预测中。 [1] [2]

## 论文发现

**Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection**

Self-RAG 通过生成任务输出和间歇性的特殊标记（即反思标记）来端到端地训练任意语言模型，以学习根据任务输入反思其自身的生成过程。 [1]

**Toolformer: Language Models Can Teach Themselves to Use Tools**

Toolformer 通过一种自监督方式训练，使语言模型能够自行决定何时调用外部 API、传递哪些参数以及如何将结果整合到未来的 token 预测中。 [2]

## 原文摘录

[1] selfrag:0004:6b66557d0f52 · Introduction

> This work introduces Self-Reflective Retrieval-augmented Generation (SELF-RAG) to improve an LLM’s generation quality, including its factual accuracy without hurting its versatility, via on-demand retrieval and self-reflection. We train an arbitrary LM in an end-to-end manner to learn to reflect on its own generation process given a task input by generating both task output and intermittent special tokens (i.e., reflection tokens). Reflection tokens are categorized into retrieval and critique tokens to indicate the need for retrieval and its generation quality respectively (Figure 1 right). In particular, given an input prompt and preceding generations, SELF-RAG first determines if augmenting the continued generation with retrieved passages would be helpful.

[2] toolformer:0001:3c577cb0e159 · Abstract

> Abstract Language models (LMs) exhibit remarkable abilities to solve new tasks from just a few examples or textual instructions, especially at scale. They also, paradoxically, struggle with basic functionality, such as arithmetic or factual lookup, where much simpler and smaller specialized models excel. In this paper, we show that LMs can teach themselves to use external tools via simple APIs and achieve the best of both worlds. We introduce Toolformer, a model trained to decide which APIs to call, when to call them, what arguments to pass, and how to best incorporate the results into future token prediction. This is done in a self-supervised way, requiring nothing more than a handful of demonstrations for each API.

引用审核通过 4/4 条。范围仅限本地论文库。
