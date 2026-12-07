# TUI Agent

一个通过 DeepSeek API 提供终端对话和工具调用能力的 Python Agent。项目按综合任务要求逐步开发中。

## 功能进度

- [x] 终端多轮对话
- [x] 读取工作目录中的文件
- [x] 运行命令前确认
- [x] 修改文件前确认并展示 diff
- [x] 危险命令警告与敏感文件保护
- [ ] 命令运行沙箱完善
- [x] 自动和手动对话上下文压缩

## 环境要求

- Python 3.10 或更高版本
- DeepSeek API

## API 配置

程序从环境变量读取 API 地址、密钥和模型名。课程中已配置过这些变量时，可以沿用现有配置。变量名为：

- `OPENAI_BASE_URL`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`

`.env.example` 是不含真实密钥的配置示例。PowerShell 中可以在启动程序前设置当前终端会话的变量：

```powershell
$env:OPENAI_BASE_URL = "https://api.deepseek.com"
$env:OPENAI_API_KEY = "你的 DeepSeek API key"
$env:OPENAI_MODEL = "deepseek-chat"
```

不要把真实 API key 写入 `.env.example` 或提交到仓库。

## 运行

在项目根目录运行：

```powershell
python main.py
```

程序会持续读取输入并显示模型回复。对话期间会保留本次会话的历史，输入 `/compact` 手动压缩较早的对话，输入 `/exit` 退出。对话长度超过约 12,000 个估算 token 时会自动压缩，同时保留最初的任务说明。`--workspace` 指定文件工具可以访问的目录，默认为当前目录。例如：

```powershell
python main.py --workspace .
```

运行前需要按上面的说明配置 API 环境变量。

## 测试

运行本地配置测试：

```powershell
python -m unittest discover -s tests
```
