## 环境安装

环境配置可参考 [NVIDIA NeMo 官方安装指南](https://docs.nvidia.com/nemo-framework/user-guide/25.11/installation.html)。仓库中的 NeMo 运行时要求 Python 3.10 或更高版本、PyTorch 2.6 或更高版本。使用 GPU 时，请选择与本机 CUDA 环境匹配的 PyTorch 版本。

## 代码结构

- `whisper_normalizer/` 包含文本归一化代码。
- `code/` 包含 GALA 的训练和推理脚本。
- 其余内容为 GALA 实现及相关文件。

## 运行推理和训练

在本 README 所在的 GALA 目录运行以下命令。

**批量推理**。

```bash
python reproduce.py evaluate 
```

**训练**

```bash
python reproduce.py train 
```
