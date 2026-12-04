# Qwen4-35B-A3B on dual RTX 5090

双 RTX 5090 的 SGLang NVFP4 配方、原生 MTP A/B 和性能矩阵。1M 配方实测通过单条和两条并发提交的 1,044,480 token 冷输入，每条生成 512 token。

## 模型与部署

| 项目 | 本次配置 |
|---|---|
| 原始模型 | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)，多模态 MoE，主干 35B / 约 3B 激活，另有 PLE N-gram 嵌入和原生 MTP |
| 实际权重 | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)，固定修订 `7d83fac3c8f038eebf69d6373e332853fb5001a7` |
| 权重分工 | 路由专家 NVFP4 W4A4 checkpoint，PLE 表 FP8 并卸载到主机 RAM，注意力、共享专家、原生 MTP 保留源精度。SGLang 自动选择专家计算后端 |
| 推理缓存 | FP4 主 KV、FP8 QSA 索引、BF16 GDN 循环状态 |
| 实测环境 | Ubuntu 24.04.5 LTS、驱动 620.73.04、2× RTX 5090（每卡 32,607 MiB）、同 NUMA、TP=2、251 GiB 主机 RAM，无 GPU P2P |
| SGLang | `0.5.24.dev1+gcd1dc28`，官方镜像 `lmsysorg/sglang` linux/amd64 摘要 `sha256:1a2931d9cb1e2815cc08b05b9c92a83a0e319ccf9519514dc31ccb2affc8165f` |

NVFP4 权重和 FP4 KV 是两套独立的量化。上述镜像在 5090 上为 Qwen4 自动选用 `fp4_e4m3_block16` 主 KV。模型发布规格支持原生百万上下文，默认配方单请求上限为 262,144，另有实测的 1M 配方。 [SGLang 官方配方](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B)

## 模型为何比普通 35B 权重大

Qwen4-35B-A3B 的 35B 是主干总参数，约 3B 每 token 激活。模型还有约 20B 参数的 PLE N-gram 嵌入和原生 MTP。PLE 通过相邻 token 的组合查询额外嵌入，属于推理权重。Tokenizer 的词表负责给文本分词，两者是独立组件。

直接读取该 NVFP4 checkpoint 的 safetensors 分片头，PLE 包含 128 个 FP8 张量，加一个 F32 缩放张量，共 **20,480,458,756 字节（20.48 GB / 19.07 GiB）**，占完整权重 **46,861,194,748 字节（46.86 GB）** 的约 44%。权重格式中的整套 PLE 仍占磁盘空间。运行时 `--ple-offload-embedding` 使表分片不在 GPU 上分配，采用 pinned host RAM 后端按需查表。GPU 放路由专家、其余计算权重、MTP 和 KV/循环状态。这样以主机内存和查表传输开销换取更多双卡显存空间。这里没有单独 A/B 测 PLE 卸载的速度影响。

### 复刻

先确保 Docker 能访问 NVIDIA GPU，并用 `nvidia-smi topo -m` 选同 NUMA 节点的两张卡。预留约 47 GB 模型下载空间以及镜像、解压和编译空间。主机 RAM 要同时容纳卸载表和加载工作区。本表记录的是实测主机条件。

```sh
hf download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision 7d83fac3c8f038eebf69d6373e332853fb5001a7 \
  --local-dir ./weights/radixark-nvfp4

MODEL_DIR=./weights/radixark-nvfp4 GPU_PAIR=0,1 MTP=on bash serve.sh
```

启动时会执行固定修订仓库提供的远程模型代码，并编译或预热 CUDA 内核。等待健康检查后再发请求。

```sh
curl -fsS http://127.0.0.1:8010/health
curl -fsS http://127.0.0.1:8010/v1/models
curl -fsS http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B","messages":[{"role":"user","content":"用两句话解释推测解码。"}],"reasoning_effort":"none","max_tokens":128}'
```

### 1M 配方

```sh
MODEL_DIR=./weights/radixark-nvfp4 GPU_PAIR=0,1 PROFILE=1m MTP=on bash serve.sh
python3 bench/long-context.py http://127.0.0.1:8010 > long-context.jsonl
```

该配方设置 `--context-length 1048576 --max-total-tokens 2293760`，为 QSA 长输入临时工作区留显存。相同设置只提高上下文上限时，启动分配了 2,743,424 token 的池，但预填充近 1M 输入时发生 CUDA OOM。限池后，实际共享 KV 为 **2,293,760 token**。256K 仍是脚本默认配置。 [长上下文测评记录](REPORT.md#百万上下文扩展验收)

### 16 路吞吐配方

```sh
MODEL_DIR=./weights/radixark-nvfp4 GPU_PAIR=0,1 PROFILE=decode16 MTP=on bash serve.sh
python3 bench/decode-ceiling.py http://127.0.0.1:8010 --gpus 0,1 > decode16.jsonl
```

此配方活动槽和 decode CUDA Graph 均为 16，单请求上限 256K，KV 池 1,048,576 token。代码共同解码窗口实测 **373 / 1,194 / 1,875 / 2,695 tok/s**，分别对应 1 / 4 / 8 / 16 路。各档使用同一代码任务与共同解码窗口口径。百万上下文容量使用独立 1M 配方。 [对照报告](REPORT.md#n-路共同解码吞吐)

### 48 路吞吐配方

```sh
MODEL_DIR=./weights/radixark-nvfp4 GPU_PAIR=0,1 PROFILE=decode48 MTP=on bash serve.sh
python3 bench/decode-ceiling.py http://127.0.0.1:8010 --gpus 0,1 --levels 16 24 48 > decode48.jsonl
```

显式配置 48 个活动请求、48 的 Decode CUDA Graph 上限和 256 个 GDN 状态槽。最后一项决定调度器是否真的允许 48 路。默认 214 个状态槽时，调度器只给了 42 个活动请求。当前配方 KV 池为 1,048,576 token。

同一实例 16 / 24 / 48 路共同解码输出速率，代码为 **2,697 / 3,055 / 3,952 tok/s**，持续文本为 **1,867 / 2,147 / 2,836 tok/s**。 [测评细节](REPORT.md#24-与-48-路扩展)

### 性能测试

用 `MTP=off` 和 `MTP=on` 分别启动同一 GPU 对。在两个稳定进程上依次运行同一轮 A/B，重启服务后再比较另一组。

```sh
python3 bench/ab.py http://127.0.0.1:8010 > mtp-on.jsonl
python3 bench/matrix.py http://127.0.0.1:8010 > matrix-on.jsonl
```

- Prefill 以只生成 1 token 的独立冷请求测试，合计输入除以整个批次的端到端时间，包含排队、调度和首 token 开销。
- 单流 decode 统计首个输出块之后的生成速度。四路合计输出除以整批墙钟时间。
- 代码和中文复盘用构造样本、固定输出上限，速度不评价回答的内容正确性。
- 详细负载和实测数值见 [测试报告](REPORT.md)。原始日志见 [results](results/)。
