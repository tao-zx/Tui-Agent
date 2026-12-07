# TUI Agent

一个通过 OpenAI 兼容的 Chat Completions API 提供终端对话和工具调用能力的 Python Agent。可配置兼容此接口的模型服务。

## 功能进度

- [x] 终端多轮对话
- [x] 读取工作目录中的文件
- [x] 运行命令前确认
- [x] 修改文件前确认并展示 diff
- [x] 危险命令警告与敏感文件保护
- [x] 命令在指定工作目录运行并设置超时
- [x] 自动和手动对话上下文压缩

## 环境要求

- Python 3.10 或更高版本
- 提供 OpenAI 兼容 Chat Completions 接口的模型服务及其 API 凭据
- 项目只使用 Python 标准库，不需要安装第三方依赖

## API 配置

程序从环境变量读取 API 地址、密钥和模型名。变量名采用 `OPENAI_` 前缀，但不要求使用 OpenAI 服务；请按所选服务商提供的兼容接口地址和模型名填写：

- `OPENAI_BASE_URL`
- `OPENAI_API_KEY`
- `OPENAI_MODEL`

`.env.example` 使用 DeepSeek 作为示例，不含真实密钥。PowerShell 中可以在启动程序前设置当前终端会话的变量。使用其他兼容服务时，替换成该服务商提供的 API 地址、密钥和模型名：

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

## 工具与安全

- 文件工具只接受工作目录内的相对路径，会拒绝路径穿越、绝对路径、越界符号链接以及 `.env`、`.ssh` 等敏感路径。
- `read_file` 用于读取 UTF-8 文本文件。
- `write_file` 用于创建或整体写入文件。`replace_in_file` 用于替换恰好出现一次的文本。两者都会先显示 diff 并等待确认。
- `run_command` 会显示命令和工作目录，等待确认后才执行，超时为 30 秒，输出最多保留 3,000 个字符。
- `rm -rf`、`sudo`、`git push` 和涉及 `.env`、`.ssh` 的命令会显示警告。警告依赖命令文本匹配，仍需在确认前仔细检查命令。

命令的当前目录会设为 `--workspace` 指定的位置，但这本身不是操作系统级沙箱。确认运行命令后，命令仍以启动 Agent 的当前用户权限执行，可能访问工作目录之外的资源。不要批准不理解或不信任的命令。

## 测试

运行本地配置测试：

```powershell
python -m unittest discover -s tests
```
