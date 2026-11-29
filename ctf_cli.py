"""Shared argparse definitions for the toolkit commands (standard library only)."""
import argparse
import string
import sys

import ctf_common as C



# 全局参数（7 个）的唯一定义；主解析器和各子命令解析器都注册一遍，
# 子命令后的副本用 SUPPRESS 默认值，这样"全局参数写在子命令前后都行"。
class _ChunkAction(argparse.Action):
    """记录 --chunk 是否被显式给出（默认值 = 自动档，显式给出则完全尊重用户值）。"""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, '_chunk_explicit', True)


_GLOBAL_SPECS = (
    (('--backend',), dict(default='auto', choices=['auto', 'torch', 'numpy'],
                          help='计算后端：auto=torch-cuda→torch-cpu→numpy（默认 auto；子命令前后均可）')),
    (('--chunk',), dict(type=int, default=1 << 16, action=_ChunkAction,
                        help='每批候选数（默认 65536=自动档：mtscan 按后端/内核自动选 256K~64M；'
                             '显式给出时完全尊重该值；显存不足时自动减半；子命令前后均可）')),
    (('--json',), dict(action='store_true', default=False,
                       help='结果行改为单行 JSON（机器可读；子命令前后均可）')),
    (('--quiet',), dict(action='store_true', default=False,
                        help='抑制横幅与进度，只保留结果行（子命令前后均可）')),
    (('--no-progress',), dict(action='store_true', default=False,
                              help='不打印进度/ETA，结果仍输出（子命令前后均可）')),
    (('--checkpoint',), dict(default='', metavar='FILE',
                             help='断点文件：每块落盘一次，中断后从上次位置续跑（子命令前后均可）')),
    (('--reset-checkpoint',), dict(action='store_true', default=False,
                                   help='忽略已有断点，从头开始（子命令前后均可）')),
)


def _add_global_args(parser, *, after_sub=False):
    """注册全局参数；after_sub=True 时默认置 SUPPRESS，避免覆盖子命令前已解析出的值。"""
    for flags, kw in _GLOBAL_SPECS:
        kw = dict(kw)
        if after_sub:
            kw['default'] = argparse.SUPPRESS
        parser.add_argument(*flags, **kw)


def gpu_parser(*, prog=None, epilog=None):
    ap = argparse.ArgumentParser(
        prog=prog, description="gpu_crack — GPU 批量爆破/校验框架（完整说明见 CLI_REFERENCE.md）",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=epilog)
    _add_global_args(ap)
    sub = ap.add_subparsers(dest="cmd", required=True,
                            metavar="{bench,mtscan,sboxscan,ksscore,lfsrscan}")

    p = sub.add_parser("bench", help="基准测试：当前机器/后端的吞吐（正式搜索前先跑）")
    _add_global_args(p, after_sub=True)
    p.add_argument("--markdown", action="store_true",
                   help="输出 Markdown 表格（可直接写入 docs/bench.md；stdout 只留表格）")
    p.add_argument("--profile", action="store_true",
                   help="额外逐内核输出 GPU 时间 / launch 次数 / 占 wall 比例（诊断 GPU 利用率；"
                        "stdout 追加 [profile] 行，--json 时追加 event=profile 对象）")

    p = sub.add_parser("mtscan", help="暴力 mt19937 种子 -> 24B 密钥，与目标比对")
    _add_global_args(p, after_sub=True)
    p.add_argument("--key-hex", required=True,
                   help="目标密钥/密钥流前缀，裸 hex，1~24 字节；每个字节 = 一个 32 位输出的低 8 位")
    p.add_argument("--seed-start", type=int, default=0, help="起始种子（含），默认 0")
    p.add_argument("--seed-count", type=int, default=1 << 24, help="扫描种子个数，默认 16777216")
    p.add_argument("--twist", type=int, default=0, choices=[0, 1],
                   help="0=init_genrand 后对初始状态 temper、不 twist（魔改版常见，默认）；"
                        "1=标准 std::mt19937（先 twist 再 temper）")

    p = sub.add_parser("sboxscan", help="枚举 AES-128/192/256 S-box 破坏 (a,b)，匹配明文/密文对")
    _add_global_args(p, after_sub=True)
    p.add_argument("--plain-hex", required=True, help="明文块序列，裸 hex，16 字节整数倍且非空")
    p.add_argument("--cipher-hex", required=True, help="目标密文，裸 hex，与明文等长")
    p.add_argument("--key-hex", required=True, help="AES 密钥，裸 hex，16/24/32 字节")

    p = sub.add_parser("ksscore", help="候选密钥流 vs 目标比特一致度打分（统计淘汰）")
    _add_global_args(p, after_sub=True)
    p.add_argument("--target-hex", required=True, help="目标密钥流，裸 hex，>=1 字节")
    p.add_argument("--candidates", type=int, default=1 << 20, help="随机候选个数，默认 1048576")

    p = sub.add_parser("lfsrscan", help="多条 LFSR 并行仿真，匹配目标比特流")
    _add_global_args(p, after_sub=True)
    p.add_argument("--taps", required=True, help='抽头，如 "25:10,11,24;28:12,22,25"（tap 从 1 开始）')
    p.add_argument("--bits", required=True, help="目标输出比特流，仅含 0/1 的字符串")
    p.add_argument("--trials", type=int, default=1 << 16, help="每组随机初始状态数，默认 65536")
    p.add_argument("--rng-seed", type=int, default=1, help="随机种子，默认 1（双后端结果一致）")

    return ap


def tools_parser(*, prog=None):
    ap = argparse.ArgumentParser(
        prog=prog, description='ctf_tools — CTF 密码学内核（完整说明见 CLI_REFERENCE.md）')
    ap.add_argument('--backend', default='auto', choices=['auto', 'torch', 'numpy'],
                    help='计算后端：auto=torch-cuda→torch-cpu→numpy（默认 auto）')
    ap.add_argument('--chunk', type=int, default=None,
                    help='每批候选数 / 断点粒度（默认：chacha --brute 在 GPU 上 262144、'
                         '其它 16384；xorbrute 默认 16384）')
    C.add_output_args(ap)
    C.add_sched_args(ap)
    sub = ap.add_subparsers(dest='cmd', required=True,
                            metavar='{selftest,chacha,poly1305,rs63,crc32,xorbrute,aesctr}')
    sub.add_parser('selftest', help='已知向量自测（18 项；全 PASS 退出码 0）')

    p = sub.add_parser('chacha', help='ChaCha20 密钥流生成 / 候选密钥扫描')
    p.add_argument('--target-hex', required=True, help='目标密钥流，hex（>=1 字节）')
    p.add_argument('--nonce-hex', default='000000000000004a00000000',
                   help='12 字节 = RFC7539 变体；8 字节 = 原版（64bit 计数器）；默认 12B')
    p.add_argument('--counter', type=int, default=0, help='起始计数器，默认 0')
    p.add_argument('--keys-file', default=None,
                   help='候选密钥文件：每行一个 32B hex（容忍 0x/#注释/空行）')
    p.add_argument('--brute', action='store_true', help='随机密钥搜索演示（配合 --tries/--chunk）')
    p.add_argument('--key-len', type=int, default=32, help='ChaCha20 密钥固定 32 字节（保留参数）')
    p.add_argument('--tries', type=int, default=1 << 20, help='--brute 最多尝试密钥数，默认 1048576')

    p = sub.add_parser('rs63', help='GF(256) RS(63,31) syndrome 校验 / 单字节纠错')
    p.add_argument('--code-hex', required=True, help='码字 hex，长度 1~255')
    p.add_argument('--nsym', type=int, default=32, help='校验符号数，默认 32')
    p.add_argument('--fcr', type=int, default=None,
                   help='固定 first consecutive root；不填 = 自动试 {0,1}')
    p.add_argument('--order', default='auto', choices=['auto', 'msb', 'lsb'],
                   help='系数顺序；auto = 自动试两种（默认）')
    p.add_argument('--locate', action='store_true', help='非法码字时尝试单字节纠错定位')

    p = sub.add_parser('crc32', help='CRC32 计算 / 尾部 1~2 字节爆破匹配')
    p.add_argument('--data-hex', required=True, help='原始数据 hex（任意长度）')
    p.add_argument('--target-hex', default=None, help='目标 CRC 值（1~4 字节，按大端解释）')

    p = sub.add_parser('xorbrute', help='重复 XOR 爆破（1~3 字节密钥）')
    p.add_argument('--data-hex', required=True, help='密文 hex，>=1 字节')
    p.add_argument('--max-len', type=int, default=3, help='密钥长度上限 1~3（默认 3；4 字节拒绝）')
    p.add_argument('--top', type=int, default=10, help='输出候选数，默认 10')

    p = sub.add_parser('poly1305', help='Poly1305 / ChaCha20-Poly1305 tag 计算与校验')
    p.add_argument('--key-hex', required=True,
                   help='32 字节 Poly1305 子密钥（otk||r）；给 --nonce-hex 时改为 ChaCha20 主密钥')
    p.add_argument('--msg-hex', required=True, help='消息 hex；aead 模式下按密文处理')
    p.add_argument('--aad-hex', default='', help='AEAD 附加数据 hex（默认空）')
    p.add_argument('--nonce-hex', default=None,
                   help='可选：12 字节 ChaCha20 nonce，自动由主密钥派生 otk（仅 aead 模式）')
    p.add_argument('--mode', default='plain', choices=['plain', 'aead'],
                   help='plain=原始 Poly1305（默认）；aead=ChaCha20-Poly1305 tag')
    p.add_argument('--expect-hex', default=None, help='期望 tag（16B hex）；不匹配退出码 1')

    p = sub.add_parser('aesctr', help='AES-128/192/256-CTR 密钥流 / 加解密')
    p.add_argument('--key-hex', required=True, help='16/24/32 字节 AES 密钥（128/192/256）')
    p.add_argument('--nonce-hex', required=True,
                   help='8 字节（nonce||counter64）、12 字节（GCM 风格 nonce||counter32）或 16 字节整块计数器')
    p.add_argument('--nonce-mode', default='le', choices=['le', 'be'],
                   help='计数器字节序：le=小端（默认）/ be=大端')
    p.add_argument('--mode', default='dec', choices=['ks', 'enc', 'dec'],
                   help='ks=输出密钥流；enc/dec=对 --data-hex 异或（默认 dec）')
    p.add_argument('--data-hex', default='', help='enc/dec 模式的输入数据 hex')
    p.add_argument('--length', type=int, default=64, help='ks 模式密钥流字节数，默认 64')
    p.add_argument('--counter', type=int, default=0, help='起始计数器，默认 0')
    p.add_argument('--out-text', action='store_true', help='额外打印 text = repr(out)')

    return ap


CURVES = {
    'secp256k1': dict(
        p=0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F,
        a=0, b=7,
        gx=0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
        gy=0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8),
    'p256': dict(
        p=0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFF,
        a=0xFFFFFFFF00000001000000000000000000000000FFFFFFFFFFFFFFFFFFFFFFFC, b=0x5AC635D8AA3A93E7B3EBBD55769886BC651D06B0CC53B0F63BCE3C3E27D2604B,
        gx=0x6B17D1F2E12C4247F8BCE6E563A440F277037D812DEB33A0F4A13945D898C296,
        gy=0x4FE342E2FE1A7F9B8EE7EB4A7C0F9E162BCE33576B315ECECBB6406837BF51F5),
}


def ext_parser(*, prog=None):
    ap = argparse.ArgumentParser(
        prog=prog, description='ctf_ext — CTF 算法族内核（完整说明见 CLI_REFERENCE.md）')
    ap.add_argument('--backend', default='auto', choices=['auto', 'torch', 'numpy'],
                    help='计算后端：auto=torch-cuda→torch-cpu→numpy（默认 auto）')
    C.add_output_args(ap)
    C.add_sched_args(ap)
    sub = ap.add_subparsers(dest='cmd', required=True,
                            metavar='{selftest,tea,speck,rc4,lcg,md5,rsa,encode}')
    sub.add_parser('selftest', help='已知向量自测（失败时退出码=失败项数）')

    p = sub.add_parser('tea', help='TEA / XTEA / XXTEA 加解密')
    p.add_argument('--mode', default='xtea', choices=['tea', 'xtea', 'xxtea'], help='算法，默认 xtea')
    p.add_argument('--op', default='decrypt', choices=['encrypt', 'decrypt'], help='加/解密，默认 decrypt')
    p.add_argument('--key-hex', required=True, help='16 字节密钥 hex')
    p.add_argument('--data-hex', required=True,
                   help='数据裸 hex；tea/xtea 须 8B 倍数，xxtea 解密须 4B 倍数且>=8B')

    p = sub.add_parser('speck', help='Speck32/64、Speck64/128、Speck128/* 单块加解密')
    p.add_argument('--key-hex', required=True, help='小端打包的密钥（k0 在最低位），可为整数形式')
    p.add_argument('--data-hex', required=True, help='2*word_bits 位的大端整数（可为整数形式）')
    p.add_argument('--op', default='encrypt', choices=['encrypt', 'decrypt'], help='加/解密，默认 encrypt')
    p.add_argument('--word-bits', type=int, default=32, choices=[16, 32, 64],
                   help='字宽 16/32/64，默认 32（64 对应 Speck128 系列）')
    p.add_argument('--key-words', type=int, default=4, help='密钥字数 2/3/4，默认 4')
    p.add_argument('--rounds', type=int, default=None, help='轮数覆盖（自定义组合必填）')

    p = sub.add_parser('rc4', help='RC4 加解密')
    p.add_argument('--key-hex', required=True, help='密钥 hex，1~256 字节')
    p.add_argument('--data-hex', required=True, help='数据裸 hex')

    p = sub.add_parser('lcg', help='LCG 参数恢复 / 状态预测')
    p.add_argument('--mod', default='2**32', help='模数：十进制/0x/裸 hex/2**k，默认 2**32')
    p.add_argument('--outs', required=True, help='>=3 个连续输出，逗号分隔（每项可为 0x/裸 hex）')
    p.add_argument('--predict', type=int, default=3, help='预测个数，默认 3')

    p = sub.add_parser('md5', help='MD5 批量哈希 / 口令爆破')
    p.add_argument('--target', required=True, help='32 字符 MD5 hex')
    p.add_argument('--charset', default=string.ascii_lowercase + string.digits,
                   help='爆破字符集，默认 a-z0-9')
    p.add_argument('--max-len', type=int, default=4, help='口令最大长度（含空串），默认 4')

    p = sub.add_parser('rsa', help='RSA 多攻击自动尝试')
    p.add_argument('--n', required=True, help='模数：十进制/0x/裸 hex（>=3）')
    p.add_argument('--e', type=int, default=65537, help='公开指数，默认 65537（>=3 的奇数）')
    p.add_argument('--c', required=True, help='密文：十进制/0x/裸 hex')

    p = sub.add_parser('encode', help='多层编码 BFS 自动解码（--all 列候选路径；--layers 按路径手动解）')
    enc = p.add_mutually_exclusive_group(required=True)
    enc.add_argument('--data-hex', help='数据以裸 hex 给出')
    enc.add_argument('--data', help='数据以原始文本给出（UTF-8）')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--all', action='store_true',
                      help='列出全部候选及其解码路径（不因命中 flag 提前停止）；自动判定对随机 token/PEM '
                           '会返回 None，用本项看路径再用 --layers 解')
    mode.add_argument('--layers', help='按给定路径手动解码，逗号分隔，如 b64,reversed,b64；'
                                       '层名 hex/b64/b32/rot13/rot47/url/reversed/xor<kk>')
    p.add_argument('--depth', type=int, help='BFS 最大深度（默认 4；--all 默认 3；范围 1~6）')
    p.add_argument('--top', type=int, default=40, help='--all 最多显示条数，默认 40')

    p = sub.add_parser('mdext', help='MD5 / SHA-1 哈希长度扩展')
    p.add_argument('--algo', default='md5', choices=['md5', 'sha1'], help='哈希算法，默认 md5')
    p.add_argument('--orig-len', type=int, required=True, help='原消息字节数（关键：必须准确）')
    p.add_argument('--digest-hex', required=True, help='原摘要（16 或 20 字节 hex）')
    p.add_argument('--append-hex', default='', help='要追加的数据 hex（如 2661646d696e3d31）')

    p = sub.add_parser('bm', help='Berlekamp-Massey：由输出比特反推 LFSR 多项式')
    p.add_argument('--bits', required=True, help='输出比特流，仅含 0/1')

    p = sub.add_parser('zipbrute', help='ZIP 口令爆破（字典或字符集掩码）')
    p.add_argument('--zip', required=True, help='zip 文件路径')
    p.add_argument('--wordlist', help='字典文件：每行一个候选口令（# 开头为注释）')
    p.add_argument('--charset', help='字符集掩码爆破（如 abc0123）')
    p.add_argument('--min-len', type=int, default=1, help='掩码最小长度，默认 1')
    p.add_argument('--max-len', type=int, default=4, help='掩码最大长度，默认 4')
    p.add_argument('--jobs', type=int, default=1, help='并行进程数，默认 1（Windows 上 spawn 开销大）')
    p.add_argument('--max-bytes', type=int, default=1 << 20, help='每个候选最多读取的明文字节，默认 1 MiB')

    p = sub.add_parser('eccscan', help='ECC 小私钥搜索：区间内找 k 使 k·G 等于给定公钥')
    p.add_argument('--curve', default='secp256k1', choices=sorted(CURVES), help='曲线，默认 secp256k1')
    p.add_argument('--pub-hex', help='未压缩公钥 04||x||y（65 字节 hex）')
    p.add_argument('--px', help='公钥 x（十进制/0x/裸 hex）')
    p.add_argument('--py', help='公钥 y（十进制/0x/裸 hex）')
    p.add_argument('--start', type=int, default=0, help='起始私钥（含），默认 0')
    p.add_argument('--count', type=int, default=1 << 20, help='搜索个数，默认 1048576')
    p.add_argument('--jobs', type=int, default=1, help='并行进程数，默认 1')

    return ap


class _MiscArgumentParser(argparse.ArgumentParser):
    """参数错误统一返回退出码 1（argparse 默认 2；CLI_REFERENCE §6 规定 ctf_misc 为 1）。"""

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f'[ctf_misc] 错误: {message}', file=sys.stderr)
        raise SystemExit(1)


def misc_parser(*, prog=None):
    ap = _MiscArgumentParser(
        prog=prog, description='ctf_misc — 取证与 Pwn 辅助（纯 CPU；完整说明见 CLI_REFERENCE.md）')
    sub = ap.add_subparsers(dest='cmd', required=True,
                            metavar='{selftest,lsb,stegscan,imgdiff,bitplane,cyclic,cycfind,gadgets,elfinfo}')
    sub.add_parser('selftest', help='自测（全 PASS 退出码 0）')

    p = sub.add_parser('lsb', help='图像 LSB 位平面穷举提取（按 magic/flag/可打印率打分）')
    p.add_argument('--img', required=True, help='图片路径')

    p = sub.add_parser('stegscan', help='文件级隐写扫描：尾附加/内嵌 magic/chunk 异常/zlib/字符串')
    p.add_argument('--file', required=True, help='待扫描文件路径')

    p = sub.add_parser('imgdiff', help='两图差异包围盒 + LSB 差异 + 可视化')
    p.add_argument('--a', required=True, help='图 A 路径')
    p.add_argument('--b', required=True, help='图 B 路径')
    p.add_argument('--out', default=None, help='差异可视化图输出路径（文件，父目录自动创建）')

    p = sub.add_parser('bitplane', help='单 bit 平面导出为 PNG')
    p.add_argument('--img', required=True, help='图片路径')
    p.add_argument('--plane', type=int, default=0, help='位平面 0~7，默认 0')
    p.add_argument('--channel', type=int, default=0, help='RGB 通道 0~2，默认 0')
    p.add_argument('--out', default=None, help='PNG 输出路径（文件，不是目录）')

    p = sub.add_parser('cyclic', help='生成 pwntools 兼容 de Bruijn 循环模式')
    p.add_argument('--length', type=int, default=200, help='模式长度，默认 200（上限 26^4）')

    p = sub.add_parser('cycfind', help='在数据中定位循环模式偏移')
    p.add_argument('--data-hex', required=True, help='崩溃数据，裸 hex')
    p.add_argument('--length', type=int, default=4096, help='模式长度，默认 4096')

    p = sub.add_parser('gadgets', help='ROP gadget 搜索（ret/retf/ret imm16/syscall 结尾）')
    p.add_argument('--file', required=True, help='二进制文件路径')
    p.add_argument('--filter', default=None, help='只保留含该子串的 gadget，如 "pop rdi"')
    p.add_argument('--max-insn', type=int, default=6, help='gadget 最大指令数，默认 6')
    p.add_argument('--bits', type=int, default=64, choices=[32, 64], help='架构位数 32/64，默认 64')

    p = sub.add_parser('elfinfo', help='ELF 概览：架构/保护/导入/PLT/GOT')
    p.add_argument('--file', required=True, help='ELF 文件路径')

    return ap


PARSERS = {
    'gpu_crack.py': gpu_parser,
    'ctf_tools.py': tools_parser,
    'ctf_ext.py': ext_parser,
    'ctf_misc.py': misc_parser,
}
