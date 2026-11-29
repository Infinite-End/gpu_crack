# gpu_crack — GPU 批量爆破 / 校验工具箱

> English: a GPU-accelerated CTF toolkit for batch brute-force and triage — MT19937 seed scan, AES S-box
> fault scan, ChaCha20/RC4/AES-CTR keystream, RS(63,31), TEA/Speck, LCG recovery, MD5 cracking,
> RSA multi-attack, multi-layer decoding, image LSB/stegscan, ROP gadgets and ELF recon.
> Command-line only, backend auto-select (torch CUDA → CPU → numpy). Docs are in Chinese; see
> `CLI_REFERENCE.md` for every flag and exit code. Licensed MIT.

| 文档属性 | 值 |
|---|---|
| 文档版本 | v3.6（2026-11-29） |
| 工具版本 | gpu_crack toolkit v2 |
| 校验状态 | `python -X utf8 verify_all.py` 全绿（doc_lint 54 项 / 模块自测 18+32+23 项 / 主框架 54 项 / consistency 45/45 / fuzz 17 类 / 统一入口+示例 7/7） |
| 适用环境 | Windows + Python 3.15 + torch 2.14.1+cu130（无 torch 时自动回退 numpy） |
| GitHub | https://github.com/Infinite-End/gpu_crack（**public / MIT**，tag `v3.6`） |
| 配套文档 | [CLI_REFERENCE.md](CLI_REFERENCE.md)（**参数/输出/退出码以它为准**）、`skill/SKILL.md` 与 `skill/references/kernels.md` |
| 许可证 | [MIT](LICENSE) |

---

## 1. 项目定位

面向 CTF 密码学 / 取证 / Pwn 的本地批处理工具箱。核心思想：
**能并行的候选一律批量算，能用廉价判据的先算廉价判据，命中立刻早停。**

- 输入输出全部走命令行（或作为 Python 库 import），不依赖网络、不依赖交互。
- GPU 后端与 numpy 后端结果一致（`consistency.py` 交叉校验）。
- 每个功能子命令都有已知向量或「植入-找回」自测，改动后先跑自测。

## 2. 能力概览

| 模块 | 文件 | 能力 | 子命令 |
|---|---|---|---|
| 批量爆破 | `gpu_crack.py` | mt19937 种子、AES S-box 故障、比特一致度、LFSR | `bench` `mtscan` `sboxscan` `ksscore` `lfsrscan` |
| 密码学 | `ctf_tools.py` | ChaCha20、Poly1305、RS(63,31)、CRC32、XOR、AES-CTR | `chacha` `poly1305` `rs63` `crc32` `xorbrute` `aesctr` |
| 算法族 | `ctf_ext.py` | TEA/XTEA/XXTEA、Speck、RC4、LCG、MD5、RSA、多层解码、长度扩展、LFSR 反推、ZIP 爆破、ECC 小私钥 | `tea` `speck` `rc4` `lcg` `md5` `rsa` `encode` `mdext` `bm` `zipbrute` `eccscan` |
| 取证 & Pwn | `ctf_misc.py` | LSB 隐写、文件级 stego、图像差异、位平面、cyclic、ROP、ELF | `lsb` `stegscan` `imgdiff` `bitplane` `cyclic` `cycfind` `gadgets` `elfinfo` |

共 **30 个功能子命令** + 3 个模块级 `selftest`。完整参数说明见 [CLI_REFERENCE.md](CLI_REFERENCE.md)。

所有模块共用一套调度/输出参数：`--json`（单行 JSON 结果）、`--quiet`、`--no-progress`、
`--checkpoint FILE` / `--reset-checkpoint`（断点续跑）。CUDA 显存不足时 `--chunk` 会**自动减半重试**，
不需要人工调参。

## 3. 环境与解释器

### 3.1 依赖与安装

| 依赖 | 版本（本机） | 用途 |
|---|---|---|
| Python | 3.15.2 | 运行 |
| torch | 2.14.1+cu130 | GPU 后端（无则自动 numpy） |
| numpy | 2.5.4 | 数组/标量后端 |
| Pillow | 13.0.0 | `ctf_misc` 图像处理 |
| capstone | 5.0.9 | `gadgets` 反汇编 |
| pyelftools | 0.33 | `elfinfo` 解析 ELF |
| pycryptodome / cryptography | 4.2.0 / 50.0.2 | **仅** `consistency.py` 交叉校验用 |

安装（克隆后一次即可）：

```bash
git clone https://github.com/Infinite-End/gpu_crack.git
cd gpu_crack
python -m venv .venv
.venv\\Scripts\\activate        # Windows；Linux/macOS 用 source .venv/bin/activate
pip install -r requirements.txt
pip install torch   # 可选：GPU 加速；CUDA 版安装命令见 https://pytorch.org/get-started/locally/
```

只有 `numpy` 是硬性要求：没有 torch 或没有 CUDA 也能跑，GPU 内核会自动回落 numpy 后端。

### 3.2 解释器选择算法（`ctf.py`）

候选解释器按下列顺序产出（全部自动发现，代码内**不含任何硬编码本机路径**）：

1. 环境变量 `CTF_PYTHON` —— **强制采纳**（只校验文件存在，不检查 CUDA；指向非 Python 文件时会告警并回退）；
2. 运行 `ctf.py` 的当前解释器 `sys.executable`；
3. PATH 上的 `python3`；
4. PATH 上的 `python`；
5. Windows `py -0p` 登记的每个版本；
6. 工具箱目录内的 `.venv` / `venv`。

除第 1 步外，逐个用 `python -c "import torch;assert torch.cuda.is_available()"` 探测，**取第一个通过者**；全都不通过时回退到当前解释器（GPU 内核自动走 `--backend numpy` 慢路径），不会报错退出。

探测结果会缓存到用户缓存目录（Windows `%LOCALAPPDATA%\gpu_crack\`，Linux/macOS `$XDG_CACHE_HOME/gpu_crack/` 或 `~/.cache/gpu_crack/`），
键包含候选解释器列表（绝对路径 + mtime_ns + size）+ 探测类型；命中前重新 stat 选中解释器，任一变化即失效重探测，
「全都没有 CUDA → 回落当前解释器」为负缓存（6 小时后复检），Windows `py -0p` 候选列表另缓存 1 小时。
缓存读-改-写用同目录临时文件 + `os.replace` 原子替换，最后写者胜、永不写坏；不可写/损坏时静默忽略。
实测：冷启动 dispatch ≈3.1 s → 热启动 ≈0.32 s，`ctf.py help` 2.7 s → 0.10 s（help 不再探测解释器）。
`CTF_NO_PY_CACHE=1` 关闭跨进程缓存，`CTF_PY_CACHE=<路径>` 指定缓存文件，`CTF_DEBUG_TIMING=1` 打印各阶段耗时。

### 3.3 路径解析与环境变量

| 变量 | 默认值 | 作用 |
|---|---|---|
| `CTF_TOOLKIT_DIR` | 自动探测：有效时优先，否则从 `ctf.py` 向上查找 `gpu_crack.py`，再退到向上两级 | 工具箱目录（`ctf.py` 找模块脚本用）；skill 目录被单独拷出仓库时须设为仓库根 |
| `CTF_PYTHON` | 见 3.2 | 强制指定解释器 |

skill 目录：仓库内 `skill/`（统一入口 `skill/scripts/ctf.py`、文档 `skill/SKILL.md`、`skill/references/kernels.md`）。

### 3.4 后端（backend）

`--backend` 仅 `gpu_crack.py` / `ctf_tools.py` / `ctf_ext.py` 支持（`ctf_misc.py` 纯 CPU）：

| 取值 | 行为 |
|---|---|
| `auto`（默认） | torch-CUDA → torch-CPU → numpy 依次回退；CUDA 机器上 mt19937/lfsrscan 额外启用原生加速（见下） |
| `torch` | 同上（torch 不可用时静默回退 numpy；CUDA 时同样可能用原生加速） |
| `numpy` | 只用 numpy（慢但结果一致；**强制关闭**一切 CUDA/原生加速路径） |

- **原生 CUDA 加速（v3.5）**：`mtscan` / `lfsrscan` 在 `torch-cuda` 后端上，若 torch 安装目录自带 NVRTC，
  会用 `ctypes` + CUDA Driver API **运行期 JIT 融合内核**（无需 nvcc/triton）：每块 1 次 kernel launch，
  取代原先每块数千~数万次 launch（mtscan twist=1 的 launch 次数 42,493 → 9）。原生不可用或运行期失败会
  `[warn]` 后静默回退 torch/numpy 路径（输出逐字节一致）；`GPU_CRACK_NO_NATIVE=1`（或 `CTF_NO_NATIVE=1`）
  可静默关闭原生加速。
- `--chunk`：每批候选数。**不传 = 自动档**（mtscan 按后端/内存自适应：原生最大 2^26、torch-cuda
  2^18（twist=0）/2^16（twist=1）、CPU 2^16；`ctf_tools` 的 `chacha --brute` GPU 默认 262144、CPU 16384）；
  显式传值完全尊重。8 GB 显存 OOM 时把它减半（如 `--chunk 8192`）。

## 4. 快速开始

```powershell
$py = 'python'                          # 需装有 torch + CUDA 的解释器
$ctf = '.\skill\scripts\ctf.py'

# 0) 先摸当前机器吞吐（换机器/驱动必跑）
& $py .\gpu_crack.py bench

# 1) 弱随机数：暴力 mt19937 种子（2^32 全空间约 8 分钟）
& $py .\gpu_crack.py mtscan --key-hex ac2f75c043fbc36709d315f2 --seed-count 4294967296

# 2) 统一入口（自动选解释器、自动把 --backend/--chunk 挪到正确位置）
python $ctf selftest
python $ctf rsa --n 0x... --e 65537 --c 0x...
python $ctf xorbrute --data-hex 1b37373331363f78 --max-len 1
```

最小可用样例（每条都可直接粘贴运行）：

```powershell
# XOR 单字节（经典向量）
python $ctf xorbrute --data-hex 1b37373331363f78151b7f2b783431333d --max-len 1

# 图像 LSB
python $ctf lsb --img chal.png

# RSA 自动攻击
python $ctf rsa --n 0x... --e 65537 --c 0x...

# TEA 单块（全零 key/明文的标准向量，输出小端显示）
python $ctf tea --mode tea --op encrypt --key-hex 00000000000000000000000000000000 --data-hex 0000000000000000
```

## 5. 统一入口 `ctf.py`

```
python ctf.py <module-or-subcommand> [参数...]
python ctf.py selftest      # 四个模块组合自测（gpu bench + 3×selftest）
python ctf.py selfcheck     # 统一入口自身自检（不跑内核、不需要 GPU）
python ctf.py help [module] # 总帮助 / 单个模块帮助（等价于 help <module>）
```

- 模块名即子命令名，见第 2 节；每个模块的 `--help` 可用 `python ctf.py <sub> --help` 查看（`ctf.py help <sub>` 等价）。
- `--backend/--chunk` 放在模块名前后都行；对 `ctf_misc.py` 这类不支持全局参数的模块会提示并忽略，
  对 `ctf_ext.py` 传 `--chunk` 也会提示「已忽略」而不是报错。`ctf.py -- <module> ...` 可显式结束全局参数解析。
- `selfcheck` 只跑调度器自身单元自检（参数搬运/退出码聚合/缓存/回退表/插件容错），不跑内核、不需要 GPU，约 2 s。
- 退出码与模块一致（见 [CLI_REFERENCE.md §6](CLI_REFERENCE.md#6-退出码矩阵)）；`selftest` 为四个模块退出码按位 OR 聚合。
- 解释器探测结果有缓存（见 §3.2），连续调用不再重复 `import torch` 探测。

随包还提供 `filehash` 文件摘要校验与 `bindiff` 二进制文件比较。两者均分块读取普通文件，支持 JSON 输出。用法见 [CLI_REFERENCE.md §0.3](CLI_REFERENCE.md#03-插件内核plugins)。

## 6. CLI 通用契约（摘要）

> 完整规定（含每个子命令的参数表/输出形态/退出码）见 **[CLI_REFERENCE.md](CLI_REFERENCE.md)**。

| 项目 | 约定 |
|---|---|
| 参数格式 | 形如 `--key-hex <值>`；布尔开关写作 `--locate`。整数/hex 的具体格式按子命令注释（见 CLI_REFERENCE） |
| 输出 | stdout = 人类可读结果；stderr = 错误。命中行含 `★` 标记 |
| 退出码 | `0` 成功（未命中/未攻破也是 0，靠输出判断）；`1` 自测失败/校验不匹配；`2` 参数或输入错误 |
| 错误 | 不向终端抛 traceback（内部 bug 除外）；解析请以退出码为准，不要匹配中文文案 |
| 编码 | UTF-8；Windows 控制台建议统一入口或加 `-X utf8`（`PYTHONUTF8=1`） |
| 随机性 | `ksscore`、`chacha --brute` 不可复现；`lfsrscan --rng-seed` 固定即复现；其余确定性 |
| 全局参数位置 | `gpu_crack.py`：子命令前后均可；`ctf_tools.py` / `ctf_ext.py`：须写在子命令前（`ctf_ext.py` 的 `--chunk` 为「提示忽略」）；走 `ctf.py`：任意位置 |

## 7. 库 API（Python import）

```python
import sys; sys.path.insert(0, r'.')
import gpu_crack as G

G.init_backend('torch')            # 'auto' | 'torch' | 'numpy'
T = G.xp()                         # 当前张量库（torch 或 numpy）
DEV = G.DEV                        # torch.device('cuda') 或 None

# 批量 mt19937：种子 -> 密钥（nbytes 可选 1~24，只算需要的前缀字节）
seeds = T.arange(1_000_000, dtype=T.int64, device=DEV)
keys = G.mt19937_keys(seeds, twist=False)               # [N,24] uint8
keys12 = G.mt19937_keys(seeds, twist=False, nbytes=12)  # [N,12] uint8（更快）

# 比特一致度打分（1D 目标 -> [N]；2D 目标 -> [N,M]）
score = G.bit_agreement(keys, T.tensor([0xac,0xf7,0x5c,0x04], dtype=T.uint8, device=DEV))

# 批量 AES-192 单块（fast path：单密钥 + 每候选不同 S-box 破坏位）
ct = G.aes192_ecb(blocks, key_t, None, a_idx, b_val)          # blocks/key_t/a_idx/b_val 见函数 docstring

# 其他模块同理：ctf_tools / ctf_ext / ctf_misc 的 cmd_* 与内核函数均可直接 import
```

约定：内核函数返回 numpy（`G.from_dev()` 可把 torch 张量搬回 CPU numpy）；后端用 `init_backend()` 切换。
更细的签名见各模块 `cmd_*` 函数与 [CLI_REFERENCE.md](CLI_REFERENCE.md)。

## 8. 验证与回归

六层验证，**改代码后跑 `verify_all.py` 一键全跑**（从底层往高层，失败先修下面层）：

```
python -X utf8 verify_all.py                  # 全部层
python -X utf8 verify_all.py --backend numpy  # 无 GPU / Windows CI
python -X utf8 verify_all.py --quick --only doc,fuzz   # 快速/局部
```

`verify_all.py` 把 6 层展开为 **9 个执行步骤**（模块自测 3 步、dispatcher/examples 各 1 步），
结尾打印 `9/9 个步骤通过，覆盖 6 个验证层`。解释器自动选第一个能 `import numpy` 的 Python
（`CTF_PYTHON` → 当前解释器 → 仓库 `.venv` → PATH → `py -0p`；当前解释器可用时零探测），
一个都没有则 rc=2 并提示，不会逐层报 `ModuleNotFoundError`。

| 层级 | 命令 | 期望 |
|---|---|---|
| 1. 文档一致性 | `python -X utf8 doc_lint.py` | `DOC-LINT: ALL PASS`（参数/模块/计数/版本/矩阵与真实 CLI 对齐） |
| 2. 模块自测 | `python -X utf8 ctf_tools.py selftest`（`ctf_ext.py` / `ctf_misc.py` 同理） | 全 PASS，退出码 0（v3.5：ctf_tools 18 / ctf_ext 32 / ctf_misc 23 项断言） |
| 3. 主框架自测 | `python -X utf8 selftest.py` | 54 项断言全 PASS，退出码 0（AES-128/192/256 NIST、mt19937 双后端、植入-找回、原生/回退对拍、断点/JSON 契约） |
| 4. 跨实现一致性 | `python -X utf8 consistency.py` | `通过 45/45`（原有 32 条 + 新增 13 条；torch/numpy/pycryptodome/cryptography/hashlib/zlib 交叉） |
| 5. 差分模糊测试 | `python -X utf8 fuzz_kernels.py --quick` | 17 类内核差分对拍（`--quick` 下 dual_backend 跳过，加 `--backend torch` 为 17/17；独立参考实现/第三方库） |
| 6. 组合自测 + 示例 | `python .\skill\scripts\ctf.py selftest`；`python examples/make_examples.py --check` | 四模块全 PASS；示例命令逐条复跑通过 |
| 附：入口/公共层自检 | `python .\skill\scripts\ctf.py selfcheck`；`python -X utf8 ctf_common.py` | 参数搬运/退出码/缓存/回退表全 PASS |
| 附：GPU 利用率 | `python -X utf8 gpu_profile.py --selfcheck`；`--save/--compare/--inproc` | 工具自检 23/23 PASS；CLI+inproc 测量 GPU busy%/kernel 时间（v3.5 新增） |

新增内核的验收标准：① 有已知向量或植入-找回；② 双后端一致；③ 参数错误走干净报错（rc=2/1，无 traceback）；
④ 在 `consistency.py`、`fuzz_kernels.py` 或模块 `selftest` 中留下断言。

## 9. 性能基线

> 数据为 2026-11-10 v3.5 本机实测（RTX 5070 Laptop 8 GB，Python 3.15，torch 2.14.1+cu130）。
> 同一内核随驱动/温度/并发最多相差 2~3 倍，**以 `bench` 的即时输出为准**，勿把历史数字当承诺。
> 端到端 CLI 数字包含 ~2.3 s 的 Python/torch 启动地板；「计算段」数字扣除启动成本，更能反映 GPU 利用率。

| 内核 / 用例 | v3.5 实测 | 用法 / 备注 |
|---|---|---|
| `popcount_matrix` | ~1000 M/s | 比特一致度打分基元 |
| `mt19937_keys`（torch） | 24B ~30 M 种子/s（bench） | 库 API，`nbytes=` 按需截断 |
| `mtscan` native（twist=0） | 计算段 **16.3 G 种子/s**（50M=3.1 ms，1 次 launch） | 旧 torch 路径 21 M/s；CLI 端到端 50M 2.44 s |
| `mtscan` native（twist=1） | 计算段 **1.5 G 种子/s**（10M=6.8 ms） | 旧 0.49 M/s；CLI 端到端 10M **8.33×** |
| `mtscan` torch 回退 | 12B 稳态 ~63 M/s；3B ~294 M/s | 无原生/无 CUDA 时 |
| `mt19937_keys`（numpy） | ~2.5 M 种子/s | 无 GPU 时 |
| `lfsrscan` native | 65536×512 拍 kernel 0.27 ms（~322×） | launch 1285→10；n>63 走位打包回退 |
| `aes192_ecb` | ~1.6 M 块/s（AES-128/192/256 约 2.1/1.8/1.5 M/s） | S-box 故障枚举 |
| `sboxscan` | 65,280 组合 ≈ 0.4~0.6 s（含全块验证） | 故障攻击 |
| ChaCha20（GPU 批量） | **10.9–18.3 M keys/s**（v3.4 ~1.8 M/s） | `chacha --brute` 2M 端到端 2.06× |
| `xorbrute`（GPU） | 3 字节/16B 扫描段 **0.28–0.30 s**（CPU 6.5–7.9 s，~22–24×） | CLI 端到端 2.52× |
| `md5` 爆破（GPU） | **21–39 M 候选/s**（CPU hashlib 2.4–2.55 M/s，≥10×） | 有效候选 ≥2M 自动走 GPU |
| RS63 | ~69 K 码字/s | 批量 syndrome |
| CRC32 | ~3.4 M/s（×64B） | 匹配 |
| `lsb` 大图 | 3000×3000 RGB ≈ 6.5 s；4000×4000 级 ≈ 14 s | 大图先看 `stegscan` |

> **GPU 利用率（`gpu_profile.py` 实测，v3.4→v3.5，同 CASES/安静窗口）**：
> mtscan twist1 端到端 20.23→2.43 s（8.33×，净计算 17.88→0.15 s = 119×、launch 42,493→9）；
> xorbrute 9.26→3.67 s（2.52×，净计算 4.9×）；chacha 6.03→2.94 s（2.06×，净计算 5.6×）；
> mtscan twist0 3.45→2.44 s（1.41×，净计算 6.8×）；lfsrscan 2.78→2.42 s（1.15×，净计算 3.1×）。
> 优化后端到端 busy% 反而下降，是因为净计算被压到 0.15 s 级、wall 被 ~2.3 s 启动地板支配——
> **真正的计算段 GPU 基本满载**（native 内核 GPU 占比 89~100%，`netbusy%` 截断为 100）。
> 仍为 CPU-bound：`eccscan`（单进程 CPU）、`bench`/`sboxscan`/`ksscore`（启动地板主导）。
> 复现：`python -X utf8 gpu_profile.py --subtract-startup --repeat 2 --save after.json --compare before.json`
> 或加 `--inproc` 看 kernel 时间/launch 数。

性能设计原则（选型时遵守）：
1. 先算廉价判据（前缀 XOR+popcount），再算完整 tag/加密；
2. 分块执行、命中早停，显存不足自动/手动降 `--chunk`；GPU 路径默认自动档；
3. 常量移出批量（如 AES round key 在 CPU 算一次再广播）；
4. 串行依赖截断（mt19937 只要前 24 个状态就只算 24 步；twist=1 只 init 到 396+L）；
5. 固定 shape 的串行链优先融合成单 kernel（原生 NVRTC），消除 launch-bound；
6. 测吞吐前先预热（`bench` 已内置预热 + min-of-5）。

## 10. 已知限制

| 限制 | 说明 |
|---|---|
| 无 GPU 时 | 自动 numpy 回退，结果正确但慢（mt19937 已向量化，chacha/ksscore 仍明显慢） |
| 原生 CUDA 加速 | 依赖 torch 安装目录里的 NVRTC dll（本机 torch 自带）；缺失/加载失败自动回退 torch/numpy 并在运行期失败时 `[warn]`；`GPU_CRACK_NO_NATIVE=1` 可静默关闭 |
| 端到端吞吐 | CLI 启动约 2.3 s（Python+torch import）；短任务端到端被启动地板支配，批量/长扫描才体现 GPU 加速 |
| `xorbrute` | 只支持 1~3 字节密钥；密文 <8 字节时打分不可靠；4 字节直接拒绝（内存爆炸）；GPU 路径（torch-cuda）的并列分次序已显式化为「分数降序、候选序号降序」，跨版本同分候选次序可能变化 |
| `encode` | 只在结果含 flag 特征时返回「最终结果」；否则只打印中间候选（不硬凑）。随机 token / PEM 这类不像 flag 的结果自动判定为 None 时：`--all` 列出全部候选及解码路径（`--json` 给全量），`--layers b64,reversed` 按路径手动解 |
| `gadgets` | 只回溯结尾指令前 32 字节窗口（含结尾指令 33~35 字节）；`f3 c3`（rep ret）等前缀结尾不单独枚举；仅 x86-64/i386，不支持 arm64 |
| `stegscan` | JPEG 尾部用 `rfind(FFD9)`：尾部数据含 FFD9 时长度偏小、以 FFD9 结尾时**漏报**（PNG 已改为 chunk 链，无此问题）；不解析 iTXt/zTXt、不校验 PNG chunk CRC |
| `lsb` | 16-bit **彩色/带 alpha** PNG 受 Pillow 解码限制只能看高 8 位（16-bit 灰度已完整支持）；P 模式只扫调色板索引，不扫调色板 RGB 颜色值；只扫 bit0~2 |
| `elfinfo` | RELRO 只区分 Full（是/否）；不解析 partial RELRO 细分；Canary 用 `__stack_chk_fail` 字符串启发式 |
| RSA 共模/广播/p-1 素数幂 | 只有库函数，不在 CLI 五连中 |
| `md5` 爆破 GPU | 仅 torch-cuda 且有效候选 ≥2,000,000 时启用；消息长度 ≤119B（1~2 个 64B 块），超限/异常自动回退 hashlib CPU 路径 |
| `lfsrscan` 复现性 | v3.5 重写候选状态生成后，同一 `--rng-seed` 的 best 数值与 v3.4 不同；同版本内 native/torch/numpy 三路结果一致且可复现 |
| 平台 | 路径/命令示例按 Windows 写；Linux/macOS 上把 `python`/`\` 换成本机习惯即可 |

## 11. 目录结构

```
<仓库根>\
├─ gpu_crack.py       主框架（bench/mtscan/sboxscan/ksscore/lfsrscan + 批量内核库）
├─ ctf_tools.py       密码学内核（chacha/poly1305/rs63/crc32/xorbrute/aesctr）
├─ ctf_ext.py         算法族（tea/speck/rc4/lcg/md5/rsa/encode/mdext/bm/zipbrute/eccscan）
├─ ctf_common.py      共享调度（分块 + OOM 自动降档 + 进度 ETA + 断点续跑 + JSON 输出）；`python ctf_common.py` 自检
├─ ctf_registry.py    内核注册表 + `VERSION` 版本真源（子命令 → 脚本/分组/能力）；`python ctf_registry.py` 自检
├─ plugins/           插件内核目录（放 *.py + `KERNEL` 元数据即可，见 plugins/README.md）
├─ ctf_misc.py        取证 & Pwn（lsb/stegscan/imgdiff/bitplane/cyclic/cycfind/gadgets/elfinfo）
├─ selftest.py        主框架自测（42 项断言：AES-128/192/256 NIST / mt19937 双后端 / 植入-找回 / 断点/JSON 契约 / 性能）
├─ consistency.py     跨实现一致性校验（45 项固定向量 + `--fuzz N` 随机对拍）
├─ fuzz_kernels.py    差分模糊测试（独立参考实现/第三方库，17 类内核随机对拍，`--quick` 供 CI）
├─ verify_all.py      一键跑全部验证层（本表所有层，CI 与交付前用）
├─ gpu_profile.py     GPU 利用率测量/对比工具（CLI nvidia-smi 采样 + inproc torch.profiler）
├─ doc_lint.py        文档一致性检查（参数/模块/计数/版本/矩阵必须与真实 CLI 对齐）
├─ docs/bench.md      本机吞吐基准（`bench --markdown` 生成，勿手改）
├─ examples/          示例输入生成器 + 逐条跑法（`--check` 逐条复跑；examples/out/ 不入库）
├─ .github/workflows/ci.yml  CI：doc_lint + 自测 + 对拍 + fuzz + 统一入口 + 示例复跑 + verify_all + 插件/zip 契约
├─ dsh-plugin/         DeepSeek Harness 插件（把 skill/ 注册为 bundled 技能；见 dsh-plugin/README.md）
├─ build_skill_zip.py  生成/校验 skill.zip（技能 zip 安装包；--check 供 CI 做同步校验）
├─ skill.zip           skill 独立安装包（build_skill_zip.py 生成，勿手改；含工具箱，解压即用）
├─ README.md          本文件（项目说明）
├─ CLI_REFERENCE.md   完整 CLI 参考（参数/输出/退出码/示例）
├─ requirements.txt    依赖清单（pip install -r requirements.txt）
├─ .gitignore / .gitattributes
└─ skill/             skill 定义同步副本（GitHub 版；Codex / DSH 可直接注册本目录）
   ├─ SKILL.md         中文完整版（文档一致性检查的对象）
   ├─ SKILL.en.md      英文精简版（对外/英文模型用，与 SKILL.md 同步维护）
   ├─ references/kernels.md
   ├─ agents/openai.yaml   Codex skill 元数据（display_name / short_description / default_prompt）
   └─ scripts/ctf.py    统一入口
```

## 12. 变更记录

### v3.6（2026-11-29：encode 候选枚举与按路径解码、解释器感知 verify_all、CLI 重构）

> 起因：用 DSH 技能插件做首轮真实端到端测试（新 agent 加载 `ctf-toolkit` 解题，并在三道 CI/CD Goat
> 实验题上实战），暴露出工具/文档的数处问题，全部修复并补齐测试；`encode` 在「掩码绕过」场景下的盲区
> 成为本版的主要新功能。

- **`encode --all` / `--layers`（ctf_ext.py）**：自动判定只认 flag 特征，随机 token / PEM 会返回 `None`。
  `--all` 列出全部候选及解码路径（`--json` 给全量；按深度 → 类型 → 可打印率 → 长度升序排序），
  `--layers b64,reversed` 按指定链手动解；解码器收敛为 `_apply_layer` 单一真源。
- **`verify_all.py` 解释器发现**：`CTF_PYTHON` → 当前 → 仓库 `.venv` → PATH → `py -0p`，选第一个能
  `import numpy` 的；之前 PATH 上的 python 无 numpy 时 7/9 步骤报 `ModuleNotFoundError`。
- **CLI 重构**：`ctf_cli.py` 共享 argparse 构建器；统一入口 `--help` 不再探测解释器；stdlib-only 插件
  （bindiff / filehash）用当前解释器直跑；插件惰性发现；`tests/` unittest 进入 CI。
- **文档修正**：mtscan 的字节约定（每字节 = 一个 32 位输出的低 8 位）与 twist=0 语义（对初始状态 temper、
  不 twist）；mt19937 示例改为纯 Python 独立参考实现 + 固定向量，新增 `--twist 1` 示例（7/7）；
  SKILL §2 预检改为 `selfcheck` + 看 `[backend]` 行，不再用裸 `import torch` 误判。
- **输出**：`[done]` 耗时 <0.1 s 显示毫秒（原生内核 2^25 种子 1.9 ms，不再显示为 0.00s）；
  ctf_tools chacha 的 torch 只读数组 UserWarning 消除。
- 验证：verify_all 9/9；doc_lint 54 项；GitHub Actions 3.11/3.12 双矩阵 success。

### v3.5（2026-11-10：GPU 利用率提升）

> 起因：用户反馈「工具对 GPU 的使用率不够高」。基线实测（nvidia-smi 采样）除 mtscan twist=1 外
> 多数命令 GPU busy <20%，xorbrute/md5/eccscan 完全 CPU；瓶颈根因是 **launch-bound**（每块数千~数万次
> kernel launch）与 CPU↔GPU 往返。本轮由 4 个 owner 并行优化，verifier 独立做安静窗口 before/after。

- **原生 CUDA 融合内核（gpu_crack.py）**：用 torch 自带 NVRTC + CUDA Driver API（ctypes）运行期 JIT，
  把 mtscan（twist 0/1）与 lfsrscan 的整块扫描变成**每块 1 次 launch**：
  - mtscan twist0 计算段 21.3 M/s → **16.3 G seeds/s**（50M=3.1 ms）；twist1 0.49 M/s → **1.5 G/s**
    （10M=6.8 ms，launch 42,493→9；算法上免 624 步串行 twist）；
  - lfsrscan 65536×512 拍 kernel 87 ms → **0.27 ms**（~322×）；n>63 保留位打包 CPU 回退；
  - 原生不可用/失败自动 `[warn]` 回退 torch/numpy（输出逐字节一致）；`GPU_CRACK_NO_NATIVE=1` /
    `CTF_NO_NATIVE=1` 可关闭。`init_backend/BACKEND/xp()/DEV` 语义未变（其它模块不受影响）。
- **xorbrute GPU 化（ctf_tools.py）**：候选键/明文异或/整数打分/结构加分/top-k 全部在 GPU；
  3 字节/16B 扫描段 6.5~7.9 s → **0.28~0.30 s**（~22–24×），CLI 端到端 2.52×；与 CPU 路径 top 结果逐项一致
  （并列规则显式化为「分数降序、批内序号降序」，CPU/GPU/任意 chunk 一致）。
- **ChaCha20 GPU 改写（ctf_tools.py）**：uint32/int32 状态（内存减半）+ 多块并行 + 设备常驻，避免 numpy 往返；
  内核 1.8 M → **10.9–18.3 M keys/s**；`chacha --brute` 2M 从 6.54 s 降到 0.11~0.18 s（净计算），
  GPU 默认 chunk 262144。
- **MD5 爆破 GPU 批处理（ctf_ext.py）**：候选混合进制展开、padding、64 轮压缩全在 GPU，与 hashlib 逐项一致；
  吞吐 2.4–2.55 M/s → **21–39 M/s**（≥10×，整空间 15.8–16.4×）；有效候选 ≥2M 且 torch-cuda 时自动启用，
  异常/超限/`--backend numpy` 回退 CPU（输出/退出码/枚举顺序不变）。
- **可观测性**：新增 `gpu_profile.py`（nvidia-smi CLI 采样 + `--subtract-startup` 扣启动地板 + 背景负载校正
  + `--inproc` torch.profiler 统计 kernel 时间/launch/GPU 占比 + `--save/--compare`）；`bench --profile`
  逐内核输出 GPU 时间/launch 占比，bench 计时改为预热 + min-of-5。
- **验证**：selftest.py 42→54 项；ctf_tools selftest 13→18、ctf_ext 31→32；doc_lint 50 项、consistency 45/45、
  fuzz 17 类全绿；verifier 独立抽查 native/回退/numpy 多方对拍逐字节一致。
- **语义/行为变化（P3，已文档化）**：`--chunk` 默认改自动档；lfsrscan 同 seed 数值与 v3.4 不同（同版本可复现）；
  xorbrute 同分候选次序确定化；md5 阈值 2M；md5/xorbrute/chacha 端到端仍受 ~2.3 s 启动地板限制。

### v3.4（2026-11-09：skill.zip 独立安装包）

- 新增 `build_skill_zip.py`：把 `skill/` 与运行所需的工具箱、文档、示例打包成 `skill.zip`。
  zip 内是**单一顶层目录 `ctf-toolkit/`**（符合 DSH 等宿主「zip 上传技能」的安装约定：解压后
  `<dest>/SKILL.md`），且 `gpu_crack.py` 与 `SKILL.md` 同目录，因此 `scripts/ctf.py` 向上即可
  自举发现工具箱——**解压即用，无需设置任何环境变量**。
- 打包是确定性的（条目排序 + 固定时间戳 + 固定权限位）：源文件不变则 zip 字节不变；
  `python -X utf8 build_skill_zip.py --check` 校验 zip 与源文件同步（CI 已接入，改了 skill/ 或工具箱
  却忘了重建 zip 会 FAIL）。
- `skill.zip` 纳入仓库，供只支持 zip 安装技能（而非插件/目录）的宿主直接上传使用；
  需要 Python 3.11+ 与 numpy（torch/CUDA 可选，缺失时自动回落 numpy 后端）。

### v3.3（2026-11-09：DeepSeek Harness 技能插件）

- 新增 `dsh-plugin/`：DSH plugin bundle **`dsh-skill-gpu-crack`**，把仓库的 `skill/` 目录注册为 DSH
  的 `bundled` 技能 provider（技能名 `ctf-toolkit`）。零运行期依赖，不复制技能文件：`resourceBase`
  直指 `skill/`，技能正文与 `scripts/ctf.py`、`references/kernels.md` 等资源在每次加载时从仓库实时读取，
  仓库更新后无需重装插件。
  - 装载/卸载：用 DSH 的 plugin-manager（安装 spec `link:E:\gpu_crack\dsh-plugin`）或 CLI；详见 `dsh-plugin/README.md`。
  - 自带离线契约测试 `node dsh-plugin/test/smoke.mjs`（provider 形状 / 候选字段 / 正文去 frontmatter /
    资源存在 / 工具箱向上发现），不启动 DSH 也能验证。
  - 安装后模型技能目录出现 `ctf-toolkit`，加载时会给出 `Base directory for this skill: <repo>/skill`。
- 版本真源 `ctf_registry.VERSION` 升到 `3.3`，README/CLI_REFERENCE/SKILL/kernels 文档版本同步。

### v3.2（2026-11-09：全面对抗测试 + 缺陷修复 + 第六层验证）

> 方法：6 个并行 owner 各负责一个模块/基础设施范围，先对抗复现、再修根因、最后把探针固化为回归断言；
> 独立 verifier 复核（见 `reports/`，工作产物不入库）。

- **验证体系升级**：
  - 新增 `fuzz_kernels.py`：17 类内核差分模糊测试（zlib/hashlib/pycryptodome/cryptography + 自写规范参考实现），
    `--quick` 约 0.4 s 供 CI，固定 seed 可复现，失败 rc=1、harness 自检失败 rc=2。
  - 新增 `verify_all.py`：六层验证一键执行（`--backend numpy` / `--quick` / `--only` / `--json`）。
  - `consistency.py` 32 → **45** 项固定向量；`selftest.py` 重写为 **42 项断言**（原先恒 rc=0、植入-找回不断言）；
    新增 `ctf.py selfcheck`（52 项）、`ctf_common.py`（27 项）、`ctf_registry.py`（25 项）自检入口；
    `examples/make_examples.py --check`（6 条示例逐条复跑）。CI 覆盖七层 + 解释器缓存冒烟。
- **基础设施**：
  - 解释器探测跨进程缓存（热调用 2.9~3.4 s → **0.32~0.36 s**，`ctf.py help` 2.7 s → **0.10 s**）；
    `CTF_NO_PY_CACHE=1` / `CTF_PY_CACHE=<file>` / `CTF_DEBUG_TIMING=1`；`CTF_PYTHON` 指向非 Python 会告警回退。
  - 插件元数据开始采用 AST 静态读取，当时保留了动态读取回退。插件不得占用统一入口的保留命令名。
  - 断点文件升级 v2：`meta` 任务指纹（同文件换目标不再 0 扫描/误报旧命中）；写入失败去重告警、原子写。
  - `--` 结束全局解析、`help <module>`、`selftest` 尾随全局参数；`--chunk` 对不支持的模块改为「提示忽略」。
  - 版本单一真源 `ctf_registry.VERSION`；`doc_lint` 35 → **50** 项（版本/tag/能力矩阵/部署回退表/新入口引用）。
- **gpu_crack**：torch 后端命中枚举只报 1 个（P1，`nonzero` 形状）→ 256/256 双后端一致；非法 hex/taps/负种子/
  种子越界全部 rc=2 单行报错；numpy mt19937 向量化（~1000×，负种子 uint32 回绕）；bench 支持 torch-cpu；
  `--json`（新 schema）/`--markdown`（纯表格）契约；全局参数子命令前后均可；`lfsrscan` 流式打分去掉 2 GiB 矩阵；
  `mt19937_keys(..., nbytes=)` 按需截断（mtscan 3M 6.8→8.2 M/s、10M 20.5 M/s）。
- **ctf_tools**：六命令 `--json` 全被吞（P1）→ 输出 hit/result/locate/error 事件；`chacha --brute`/`xorbrute`
  接入分块调度，`--chunk/--checkpoint` 不再空转（断点 v2 + 任务指纹，xorbrute 结果与 `--chunk` 无关）；
  keys-file 容忍 UTF-8 BOM；`chacha --brute` 进度改 stderr。
- **ctf_ext**：`eccscan` 命中退出码=私钥（P1）→ rc=0；`--json` 覆盖 4/11 → **11/11**；`mdext`/`zipbrute`
  输入校验（traceback/静默误报 → rc=2）；`encode` 识别大写 `FLAG{}`；`--quiet` 抑制 rsa/encode 诊断；
  Speck 放开 `--word-bits 64`（新增 Speck128/128、128/192、128/256）。
- **ctf_misc**：`lsb` 强转 RGB 丢失 16-bit 灰度/LA alpha 隐写（P1）→ 保留原生位深；`_grade` flag 窗口
  256 B → 64 KiB；CLI 参数错误 rc=2 → **1**（对齐契约）；`elfinfo` 截断 ELF 半解析后 rc=0 → rc=1；
  `find_magics` 短签名格式校验（45 MB PNG 误报 2956 → 2 条）；`gadgets` 32 B 窗口 off-by-one；`imgdiff`
  LSB 按像素计数；`lsb` 大图 18.1 → 6.5 s、`stegscan` 45 MB 3.4 → 1.5 s。
- **文档**：README / CLI_REFERENCE / SKILL.md / kernels.md 全量对齐（版本、参数、JSON 字段表、断点 v2、
  退出码、API `nbytes`、已知限制），`docs/bench.md` 重新生成。功能子命令数保持 **30**（无新增子命令）。

### v3.1（2026-11-09：插件化 + 单点注册表）

- 新增 `ctf_registry.py`：**唯一真源**记录「子命令 → 脚本 / 分组 / 是否支持 `--chunk`·`--json`」。
  原先这张表被抄在 `skill/scripts/ctf.py`、`doc_lint.py`、README、CLI_REFERENCE 四处，加内核要改四遍。
- 新增 `plugins/` 插件目录：放一个 `*.py`（含模块级 `KERNEL = dict(name=..., help=...)` + 可执行入口）
  即可被统一入口识别，**无需改仓库任何文件**；重名以内置优先并告警，插件加载失败不影响主程序。
- 自带示例插件 `plugins/morse_decode.py`（`morse` 子命令，摩斯解码）。当前版本仅发现采用模块级 `KERNEL` 字面量的插件。
- `ctf.py` 改为从注册表取模块表，**脱离仓库部署时自动回退**到内置表（部署副本仍零配置可跑）；
  `help` 输出改为按 4 组分类 + 插件单列。
- `doc_lint.py` 的子命令清单改为从注册表反查，消除"文档与 CLI 名单漂移"的结构性风险。
- `python ctf_registry.py` 可直接打印注册表自检（内置数、分组、已发现插件）。

### v3.0（2026-11-09，本轮：工程化收尾）

- **CI**：`.github/workflows/ci.yml`，Ubuntu + Python 3.11/3.12，跑 `doc_lint`、四个模块 selftest、
  `consistency`（固定向量 + `--fuzz 25` 随机对拍）、统一入口冒烟、examples 生成。
- **examples/**：`make_examples.py` 生成 6 组可跑通示例（mt19937 密钥流、Fermat RSA、ECC 小私钥、
  LFSR 比特流、LSB PNG、假口令字典），`examples/README.md` 给出逐条命令；生成物 `examples/out/` 不入库。
- **`bench --markdown`**：吞吐基准可直接输出 Markdown 表格，本机数据生成到 `docs/bench.md`
  （新增 AES-128/256 行）。
- **`consistency.py --fuzz N`**：随机密钥长度/随机块/随机 nonce 对拍（torch ↔ numpy ↔ pycryptodome），
  默认 0 保持原有 32 项；`--fuzz 20` → 72/72。

### v2.3（2026-11-09，本轮：通用调度 + 4 个新内核）

- 新增 `ctf_common.py`：统一分块调度（CUDA OOM 自动减半重试）、进度/ETA、断点续跑、JSON 输出。
- 新增全局参数：`--json` / `--quiet` / `--no-progress` / `--checkpoint` / `--reset-checkpoint`（gpu_crack、ctf_tools、ctf_ext）。
- **AES 通用化**：`aes_ecb` 支持 128/192/256（轮数 10/12/14 按密钥长度自动判定），`sboxscan` 与
  `aesctr` 同步放开密钥长度；`aesctr` 新增 `--nonce-mode le|be` 与 12/16 字节 nonce。
- 新增 4 个内核（26 → 30 个功能子命令）：
  - `mdext`：MD5 / SHA-1 哈希长度扩展（纯 Python 压缩函数，自测对拍 hashlib）；
  - `bm`：Berlekamp-Massey 由比特流反推 LFSR 多项式与线性复杂度；
  - `zipbrute`：ZIP 口令爆破（字典 / 掩码，多进程）；
  - `eccscan`：ECC 小私钥区间搜索（secp256k1 / P-256，Jacobian 混合加法 + 交叉相乘判等，单核 ~1.1 M keys/s）。
- `mtscan` / `sboxscan` / `ksscore` 改走统一调度，获得 OOM 降档、进度 ETA、断点续跑。
- `doc_lint.py`：子命令清单与计数同步到 30。

### v2.2（2026-11-09，本轮：skill 部署化 + 可移植性）

- `skill/scripts/ctf.py`：
  - 非交互（管道/重定向）时强制 stdout/stderr 为 UTF-8，修复 harness/Codex 按 UTF-8 解码时的中文乱码；
  - 工具箱目录改为「`CTF_TOOLKIT_DIR`（校验有效）→ 从脚本位置向上查找 `gpu_crack.py` → 向上两级」，
    skill 目录嵌在仓库任意层级均可自洽，不再依赖外部环境变量；
  - 找不到 `gpu_crack.py` 时一次性明确报错并返回 2，不再静默输出四段空自测。
- `skill/SKILL.en.md`：新增英文精简版 skill 说明（面向英文模型 / 对外分发）。
- `skill/agents/openai.yaml`：新增 Codex skill 元数据。
- 文档版本统一到 v2.2（`README.md` / `CLI_REFERENCE.md` / `SKILL.md` / `kernels.md` 原先分别停在 v2.1 与 v1.0）。
- `doc_lint.py`：版本校验接受 v2.2。

### v2.1（2026-11-01，本轮：自测 + 修复 + 文档规范化）

- 修复：`gpu_crack.bit_agreement` numpy 分支漏求和（影响 numpy 后端 `ksscore`/`chacha` 最佳候选）；
  补输入校验与退出码传播。
- 修复 `ctf_tools.py` 14 处：xorbrute 打分回归（经典向量恢复）、numpy 后端 ChaCha20 崩溃、
  crc32 单字节尾爆错误、`rs63 --fcr`/`chacha --brute` 无效、keys-file 容错、poly1305/aesctr 校验等。
- 修复 `ctf_ext.py` 11 类：RSA 共模/广播/p-1/n=p²/结果校验、TEA 静默截断、Speck 参数校验、
  RC4/LCG/MD5/encode 的崩溃与无效参数。
- 修复 `ctf_misc.py` 9 组：stegscan PNG 尾数据 off-by-4 + IEND 陷阱、cyclic/cycfind 与 pwntools 不兼容、
  gadgets 漏报/误报、elfinfo NX/RELRO/PIE 判断、lsb 交织/alpha、imgdiff/bitplane 输出。
- 文档：新增 `CLI_REFERENCE.md`；`README.md` / skill 文档改为规范化结构。

### v2.0（2026-11-01）

- 基线：四模块 26 个功能子命令 + 三模块自测 + 32 项一致性校验；性能基线见第 9 节。

## 13. GitHub 仓库与跨机使用

- 仓库：https://github.com/Infinite-End/gpu_crack （**public / 开源**），标签 `v3.6`。
- 仓库根目录 = 本目录。`skill/` 是 skill 定义（`SKILL.md` / `SKILL.en.md` / `references/kernels.md` / `scripts/ctf.py` / `agents/openai.yaml`）的**同步副本**；
  修改 skill 源后需同步到 `skill/`，`doc_lint.py` 会校验镜像一致性。
- 在其它机器/其它模型上使用：
  1. `git clone` 后**无需任何路径配置**——`ctf.py` 先从 `CTF_TOOLKIT_DIR` 取工具箱目录，未设置时从脚本位置向上查找 `gpu_crack.py`；
     仅当 `skill/` 被**单独拷贝到仓库之外**（如 `~/.codex/skills/ctf-toolkit`）时，才需要把 `CTF_TOOLKIT_DIR` 指向仓库根；
  2. **解释器自动发现**：`CTF_PYTHON` → 当前解释器 → PATH 上的 `python3`/`python` → Windows `py -0p` 登记的各版本 → 仓库内 `.venv`/`venv`，取第一个 `torch.cuda.is_available()` 为真的；全都不行则回落当前解释器走 numpy 后端；
  3. 跑 `python -X utf8 doc_lint.py`（有 repo 内 `skill/` 时自动用镜像）与 `python -X utf8 consistency.py` 确认环境。
- **DeepSeek Harness（DSH）集成**：`dsh-plugin/` 是本地 DSH plugin bundle，把 `skill/` 注册为内置技能
  （技能名 `ctf-toolkit`，装载/卸载命令见 `dsh-plugin/README.md`）。技能内容实时读取仓库，无需复制。
- **zip 安装（仅支持 zip 上传技能的宿主）**：仓库根的 `skill.zip` 是自包含技能安装包（顶层目录
  `ctf-toolkit/`，含 `SKILL.md`、技能资源与整个工具箱），直接上传即可，解压后 `scripts/ctf.py`
  无需环境变量即可找到工具箱。源文件改动后运行 `python -X utf8 build_skill_zip.py` 重建，
  `--check` 可校验是否同步（CI 会拦下过期的 zip）。

## 14. 许可证

本项目以 **MIT License** 开源（见 [LICENSE](LICENSE)）。可自由使用、修改、分发、再许可与商用，
保留版权声明与许可声明即可。第三方依赖（torch/numpy/Pillow/capstone/pycryptodome/cryptography）遵循各自许可证。

