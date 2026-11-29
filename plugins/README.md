# plugins —— 第三方内核插件

把 `*.py` 放进本目录即可被统一入口识别，**不需要修改仓库里的任何文件**。

## 协议

1. 模块级提供元数据字典（字面量写法）：

```python
KERNEL = dict(name='morse', help='摩斯码解码（一句话说明）')
```

2. 脚本能被 `python plugins/<file>.py <args...>` 直接调用：结果写 stdout，出错写 stderr，
   成功返回 0、参数错误返回 2（与内置内核约定一致）。

3. 约束：
   - `name` 必须是**非空字符串**，不得与内置内核重名（重名时内置优先，启动会打 `[warn]`）；
   - `name` 也不得占用统一入口的保留命令名：`selftest` / `selfcheck` / `test` / `all` / `help`；
   - 文件名不要以 `_` 开头（会被跳过）；
   - 建议自包含，不要 import 仓库根的大模块（否则插件无法单独分发）；
   - **元数据须为字面量**：使用模块级 `KERNEL = dict(...)` 或字典字面量。动态生成或缺少
     `KERNEL` 的脚本会被跳过并告警。列出插件和运行 `doc_lint.py` 时只读取源代码。
     显式运行插件（包括 `ctf.py help <插件名>`）会启动插件脚本。
   - 统一入口的全局参数（`--json/--quiet/--backend/--chunk/--checkpoint/...`）**不适用于插件**；
     写在插件名前的全局参数会被提示忽略，插件自己的参数请写在插件名之后。

4. 同名/坏插件（语法错误、`KERNEL` 不是 dict、`name` 非法）只会被跳过并告警，不会拖垮主程序。

## 调用方式

```bash
python skill/scripts/ctf.py morse --code "... --- ..."
python plugins/morse_decode.py --code "... --- ..."      # 也可以直接跑
```

## 校验

```bash
python ctf_registry.py                          # 列出内置内核 + 已发现插件 + 注册表自检
python skill/scripts/ctf.py selfcheck           # 统一入口自检（含插件发现/容错用例）
```

第三方插件不计入 `doc_lint` 的功能子命令统计，也无需在内置文档中登记。若内置文档引用
插件选项，检查器会从插件的 `add_argument` 调用读取参数名的字符串字面量。

随包的 `filehash` 和 `bindiff` 提供流式摘要校验与文件比较，共用同目录的 `_fileio.py`。仅依赖标准库的插件可在 `KERNEL` 中声明 `stdlib_only=True`，统一入口会直接使用当前 Python。显式设置 `CTF_PYTHON` 时仍遵循解释器选择设置。
