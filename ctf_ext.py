#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ctf_ext.py — CTF 算法族内核（与 gpu_crack.py 共用后端）

子命令
------
  tea        TEA / XTEA / XXTEA 加解密（key 固定 16B；TEA/XTEA 数据须 8B 倍数）
  speck      Speck32/64、Speck64/128、Speck128/128·192·256 加解密（NSA 组合 16/4、32/3、32/4、64/2、64/3、64/4）
  rc4        RC4 加解密（key 1~256B）
  lcg        LCG 参数恢复 / 状态预测（--mod 支持 2**32 等表达式）
  md5        MD5 批量哈希 / 口令爆破（含空口令；torch-cuda 下爆破走 GPU 批处理，无 CUDA 自动回退 hashlib）
  rsa        RSA 多攻击自动尝试：小因子 → Wiener → Fermat → rho → p-1（结果经 m^e≡c 校验）
  encode     多层编码 BFS 自动解码（hex/b64/b32/url/rot13/rot47/反转/单字节 XOR；
             自动判定只认 flag 特征，随机 token/PEM 返回 None 时用 --all 看路径、--layers 按路径手动解）
  selftest   已知向量自测（失败时退出码 = 失败项数）

全局参数（必须写在子命令之前）
------------------------------
  --backend {auto,torch,numpy}   默认 auto（本模块无 --chunk）

输入约定
--------
  * 整数参数（--n/--c/--e/--outs/--mod、Speck 的 key/data）接受十进制、0x 前缀或裸 hex；
    字节串参数（tea/rc4/encode 的 --data-hex）必须是裸 hex。
  * 退出码：0=成功（未攻破/无结果也是 0）；1..N=selftest 失败项数；2=参数或输入错误
    （stderr 一行 "ctf_ext.py: error: ..."，不抛 traceback）。

用法
----
  python ctf_ext.py selftest
  python ctf_ext.py tea    --mode xtea --key-hex 000102... --data-hex aabb... --op decrypt
  python ctf_ext.py speck  --key-hex 1918111009080100 --data-hex 6574694c --word-bits 16 --key-words 4
  python ctf_ext.py rc4    --key-hex 4b6579 --data-hex 506c61696e74657874
  python ctf_ext.py lcg    --mod 2**32 --outs 1,2,3,4 --predict 3
  python ctf_ext.py md5    --target 900150983cd24fb0d6963f7d28e17f72 --charset abc --max-len 4
  python ctf_ext.py rsa    --n <hex> --e 65537 --c <hex>
  python ctf_ext.py encode --data-hex 666c61677b746573747d   (或 --data "flag{test}")
  python ctf_ext.py encode --data <blob> --all                # 自动判定 None 时：列出全部候选及路径
  python ctf_ext.py encode --data <blob> --layers b64,reversed # 按路径手动解（如 CI/CD 掩码绕过 rev|base64）

完整参数/输出/退出码见 CLI_REFERENCE.md。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
import os
import string
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_crack as G    # noqa: E402
from ctf_cli import ext_parser as build_parser, CURVES
import ctf_common as C   # noqa: E402

M32 = 0xFFFFFFFF


# =====================================================================
# CLI 公共辅助：干净报错（不抛 traceback）
# =====================================================================
def _err(msg):
    """打印一行干净的错误信息并以退出码 2 结束（等价于 argparse 报错）。

    --json 模式下同时向 stdout 写一条 {"event":"error"} 事件（与 gpu_crack/ctf_tools 一致），
    便于程序化调用方只解析 stdout 也能拿到结构化错误。
    """
    print(f'ctf_ext.py: error: {msg}', file=sys.stderr)
    try:
        if C.json_mode():
            C.emit({'event': 'error', 'error': msg})
    except Exception:                                  # noqa: BLE001  —— 输出层失败不影响报错路径
        pass
    raise SystemExit(2)


def _hex_arg(value, name):
    """解析命令行十六进制参数；非法输入 -> 干净报错而不是 traceback。"""
    try:
        return bytes.fromhex(value)
    except ValueError:
        _err(f'{name} 必须是十六进制字符串（偶数个十六进制字符），收到 {value!r}')


def _diag(msg):
    """诊断/进度行：--json 时绝不污染 stdout；--quiet 时抑制；默认照常打印（保持文本输出契约）。"""
    if C.json_mode() or C.quiet():
        return
    print(msg, flush=True)


def _iroot(x, k):
    """整数 k 次方根 floor(x**(1/k))，纯整数二进制搜索（大整数上比 float 精确）。"""
    if x < 2:
        return max(x, 0)
    lo, hi = 0, 1 << ((x.bit_length() + k - 1) // k)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** k <= x:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _parse_mod(s):
    """解析 LCG 模数：支持十进制 / 0x 前缀 / 纯 hex / `2**32` 这类幂表达式。"""
    s = str(s).strip().replace('_', '').replace(' ', '')
    if s.startswith('(') and s.endswith(')'):
        s = s[1:-1].strip()
    if '**' in s:
        base_s, _, exp_s = s.partition('**')
        base = _parse_int(base_s)
        try:
            exp = int(exp_s, 10)
        except ValueError:
            _err(f'--mod 指数无法解析: {exp_s!r}')
        if not 1 <= exp <= 4096:
            _err(f'--mod 指数必须在 1..4096 之间，收到 {exp}')
        return base ** exp
    return _parse_int(s)


# =====================================================================
# TEA / XTEA / XXTEA
# =====================================================================
DELTA = 0x9E3779B9


def tea_encrypt_block(v0, v1, k, rounds=32):
    """TEA 单块加密（标量），返回 (v0, v1)。"""
    s = 0
    for _ in range(rounds):
        s = (s + DELTA) & M32
        v0 = (v0 + ((((v1 << 4) + k[0]) ^ (v1 + s) ^ ((v1 >> 5) + k[1])) & M32)) & M32
        v1 = (v1 + ((((v0 << 4) + k[2]) ^ (v0 + s) ^ ((v0 >> 5) + k[3])) & M32)) & M32
    return v0, v1


def tea_decrypt_block(v0, v1, k, rounds=32):
    s = (DELTA * rounds) & M32
    for _ in range(rounds):
        v1 = (v1 - ((((v0 << 4) + k[2]) ^ (v0 + s) ^ ((v0 >> 5) + k[3])) & M32)) & M32
        v0 = (v0 - ((((v1 << 4) + k[0]) ^ (v1 + s) ^ ((v1 >> 5) + k[1])) & M32)) & M32
        s = (s - DELTA) & M32
    return v0, v1


def xtea_encrypt_block(v0, v1, k, rounds=32):
    s = 0
    for _ in range(rounds):
        v0 = (v0 + ((((v1 << 4) ^ (v1 >> 5)) + v1) ^ (s + k[s & 3]))) & M32
        s = (s + DELTA) & M32
        v1 = (v1 + ((((v0 << 4) ^ (v0 >> 5)) + v0) ^ (s + k[(s >> 11) & 3]))) & M32
    return v0, v1


def xtea_decrypt_block(v0, v1, k, rounds=32):
    s = (DELTA * rounds) & M32
    for _ in range(rounds):
        v1 = (v1 - ((((v0 << 4) ^ (v0 >> 5)) + v0) ^ (s + k[(s >> 11) & 3]))) & M32
        s = (s - DELTA) & M32
        v0 = (v0 - ((((v1 << 4) ^ (v1 >> 5)) + v1) ^ (s + k[s & 3]))) & M32
    return v0, v1


def _xxtea_mx(z, y, s, k, p, e):
    return ((((z >> 5) ^ (y << 2)) + ((y >> 3) ^ (z << 4))) ^ ((s ^ y) + (k[(p & 3) ^ e] ^ z))) & M32


def xxtea_encrypt(data, key, rounds=None):
    """XXTEA 加密（标准 MX 结构；data 长度自动补齐到 4 的倍数）。"""
    v = [int(x) for x in np.frombuffer(data + b'\x00' * ((-len(data)) % 4), dtype='<u4')]
    if len(v) < 2:                          # XXTEA 需要至少 2 个 32 位字
        v += [0] * (2 - len(v))
    n = len(v)
    k = [int(x) for x in np.frombuffer(key[:16].ljust(16, b'\x00'), dtype='<u4')]
    if rounds is None:
        rounds = 6 + 52 // n
    total = 0
    z = v[n - 1]
    for _ in range(rounds):
        total = (total + DELTA) & M32
        e = (total >> 2) & 3
        for p in range(n):
            y = v[(p + 1) % n]
            mx = ((((z >> 5) ^ ((y << 2) & M32)) + (((y >> 3) ^ ((z << 4) & M32)) & M32)) & M32) ^ \
                 (((total ^ y) + (k[(p & 3) ^ e] ^ z)) & M32)
            v[p] = (v[p] + (mx & M32)) & M32
            z = v[p]
    return np.array(v, dtype='<u4').tobytes()


def xxtea_decrypt(data, key, rounds=None):
    """XXTEA 解密（与 encrypt 严格互逆）。"""
    v = [int(x) for x in np.frombuffer(data, dtype='<u4')]
    n = len(v)
    if n < 2:
        return data
    k = [int(x) for x in np.frombuffer(key[:16].ljust(16, b'\x00'), dtype='<u4')]
    if rounds is None:
        rounds = 6 + 52 // n
    total = (rounds * DELTA) & M32
    y = v[0]
    for _ in range(rounds):
        e = (total >> 2) & 3
        for p in range(n - 1, -1, -1):
            z = v[(p - 1) % n]
            mx = ((((z >> 5) ^ ((y << 2) & M32)) + (((y >> 3) ^ ((z << 4) & M32)) & M32)) & M32) ^ \
                 (((total ^ y) + (k[(p & 3) ^ e] ^ z)) & M32)
            v[p] = (v[p] - (mx & M32)) & M32
            y = v[p]
        total = (total - DELTA) & M32
    return np.array(v, dtype='<u4').tobytes()


# =====================================================================
# Speck（NSA 轻量级分组密码）
# =====================================================================
def _ror(x, n, w):
    return ((x >> n) | (x << (w - n))) & ((1 << w) - 1)


def _rol(x, n, w):
    return ((x << n) | (x >> (w - n))) & ((1 << w) - 1)


# NSA 规格 (word_bits, key_words) -> 轮数
SPECK_ROUNDS = {(16, 4): 22, (32, 3): 26, (32, 4): 27,
                (64, 2): 32, (64, 3): 33, (64, 4): 34}


def speck_round_keys(key, word_bits=32, key_words=4, rounds=None):
    """
    Speck 密钥编排（NSA 规格：S^-alpha 为循环右移 alpha，S^beta 为循环左移 beta）。
    key 按小端拆词：k[0] 最低位。
    """
    w = word_bits
    alpha, beta = (7, 2) if w == 16 else (8, 3)
    if rounds is None:
        rounds = SPECK_ROUNDS.get((w, key_words), 27)
    mask = (1 << w) - 1
    k = [(key >> (w * i)) & mask for i in range(key_words)]
    l = k[1:]
    ks = [k[0]]
    for i in range(rounds - 1):
        # l_s = (k[i] + S^-alpha(l[i])) ^ i
        l_new = ((ks[i] + _ror(l[i % len(l)] if l else 0, alpha, w)) & mask) ^ (i & mask)
        k_new = _rol(ks[i], beta, w) ^ l_new
        if l:
            l[i % len(l)] = l_new
        ks.append(k_new & mask)
    return ks, alpha, beta, rounds


def speck_encrypt(pt, key, word_bits=32, key_words=4, rounds=None):
    """
    Speck 加密单块（pt 为 2w 位整数，高 w 位是 x，低 w 位是 y）。
    Speck32/64: word=16, 4 词, 22 轮  |  Speck64/128: word=32, 4 词, 27 轮
    Speck128/128: word=64, 2 词, 32 轮  |  Speck128/192: 64/3, 33 轮  |  Speck128/256: 64/4, 34 轮
    """
    w = word_bits
    mask = (1 << w) - 1
    ks, alpha, beta, T = speck_round_keys(key, w, key_words, rounds)
    x = (pt >> w) & mask
    y = pt & mask
    for i in range(T):
        x = (((_ror(x, alpha, w) + y) & mask) ^ ks[i]) & mask
        y = (_rol(y, beta, w) ^ x) & mask
    return ((x << w) | y) & ((1 << (2 * w)) - 1)


def speck_decrypt(ct, key, word_bits=32, key_words=4, rounds=None):
    """Speck 解密单块（encrypt 的严格逆运算）。"""
    w = word_bits
    mask = (1 << w) - 1
    ks, alpha, beta, T = speck_round_keys(key, w, key_words, rounds)
    x = (ct >> w) & mask
    y = ct & mask
    for i in range(T - 1, -1, -1):
        y = _ror((y ^ x) & mask, beta, w)
        x = _rol(((x ^ ks[i]) - y) & mask, alpha, w)
    return ((x << w) | y) & ((1 << (2 * w)) - 1)


# =====================================================================
# RC4
# =====================================================================
def rc4_keystream(key, n):
    S = list(range(256))
    j = 0
    kl = len(key)
    for i in range(256):
        j = (j + S[i] + key[i % kl]) & 0xFF
        S[i], S[j] = S[j], S[i]
    out = bytearray()
    i = j = 0
    for _ in range(n):
        i = (i + 1) & 0xFF
        j = (j + S[i]) & 0xFF
        S[i], S[j] = S[j], S[i]
        out.append(S[(S[i] + S[j]) & 0xFF])
    return bytes(out)


def rc4(data, key):
    ks = rc4_keystream(key, len(data))
    return bytes(a ^ b for a, b in zip(data, ks))


# =====================================================================
# LCG
# =====================================================================
def lcg_recover(outputs, modulus):
    """
    已知连续输出与模数，恢复 a, c（a*x+c mod m）。
    需要至少 3 个输出。
    方法：t_i = x_{i+1} - x_i 满足 t_{i+1} ≡ a*t_i (mod m)
    """
    xs = list(outputs)
    if len(xs) < 3:
        return None
    t = [(xs[i + 1] - xs[i]) % modulus for i in range(len(xs) - 1)]
    # a ≡ t_{i+1} * t_i^{-1} (mod m)，用 gcd 处理不可逆情形
    a = None
    for i in range(len(t) - 1):
        g = math.gcd(t[i], modulus)
        if g == 1:
            a = (t[i + 1] * pow(t[i], -1, modulus)) % modulus
            break
        # 部分可逆：解 t_{i+1} ≡ a t_i (mod m)
        if t[i + 1] % g == 0:
            m2, t2, r2 = modulus // g, t[i] // g, t[i + 1] // g
            if math.gcd(t2, m2) == 1:
                a0 = (r2 * pow(t2, -1, m2)) % m2
                a = a0
                break
    if a is None:
        return None
    c = (xs[1] - a * xs[0]) % modulus
    # 验证
    for i in range(len(xs) - 1):
        if (a * xs[i] + c) % modulus != xs[i + 1]:
            return None
    return a, c


def lcg_predict(outputs, modulus, n=1):
    r = lcg_recover(outputs, modulus)
    if not r:
        return None
    a, c = r
    x = list(outputs)
    out = []
    for _ in range(n):
        nx = (a * x[-1] + c) % modulus
        x.append(nx)
        out.append(nx)
    return out


# =====================================================================
# MD5（批量 / 口令爆破：hashlib CPU 路径 + torch-cuda 批处理路径）
# =====================================================================
_MD5_S = [7,12,17,22]*4 + [5,9,14,20]*4 + [4,11,16,23]*4 + [6,10,15,21]*4
_MD5_K = [int(abs(math.sin(i + 1)) * 2**32) & M32 for i in range(64)]
_MD5_IV = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476]

# GPU 路径参数（取值依据见 reports/opt-ext.md 的实测交叉点/调参）
_MD5_GPU_MIN_WORK = 2_000_000      # 有效候选数（min(空间, limit)）达到该值才值得走 GPU
_MD5_GPU_CHUNK_1 = 1 << 20         # 单 64B 块候选的分块大小（实测最优）
_MD5_GPU_CHUNK_2 = 1 << 19         # 跨 2 个 64B 块候选的分块大小
_MD5_GPU_MAX_BYTES = 119           # GPU 路径支持的消息字节数上限（padding 后正好 ≤2 块）


def md5_batch(msgs):
    """批量 MD5：msgs 为 list[bytes]，返回 list[bytes]（16 字节）。

    用 hashlib（C 实现已很快）；爆破路径才有 GPU 批处理，批量哈希不在此增强（见 opt-ext 报告）。
    """
    return [hashlib.md5(m).digest() for m in msgs]


# ---------------------------------------------------------------- MD5 GPU 内核
def _i32(v):
    """无符号 32bit 常量 -> int32 补码（torch.int32 的加减/异或按 2^32 回绕）。"""
    return v - (1 << 32) if v >= (1 << 31) else v


_MD5_GPU_T = None
_MD5_GPU_DEV = None


def _md5_gpu_backend():
    """探测 torch-cuda 后端：返回 True/False，并把 torch 模块/设备缓存到模块级。

    不硬依赖 gpu_crack 内部 torch 引用的具体形式（该模块可能做惰性/重构）：
    - 显式 --backend numpy（G.BACKEND == 'numpy'）一定不走 GPU；
    - 其它情况（auto/torch/未初始化）尝试使用 G.torch，必要时直接 import torch；
    - 仅当 CUDA 可用时返回 True。
    """
    global _MD5_GPU_T, _MD5_GPU_DEV
    backend = str(getattr(G, 'BACKEND', '') or '')
    if backend == 'numpy':
        return False
    if _MD5_GPU_T is not None and _MD5_GPU_DEV is not None:
        return True
    T = getattr(G, 'torch', None)
    if T is None:
        try:
            import torch as T
        except Exception:
            return False
    try:
        if not T.cuda.is_available():
            return False
        dev = getattr(G, 'DEV', None)
        if dev is None or T.device(dev).type != 'cuda':
            dev = T.device('cuda')
    except Exception:
        return False
    _MD5_GPU_T, _MD5_GPU_DEV = T, dev
    return True


def _md5_gpu_compress(M, h0, h1, h2, h3):
    """MD5 压缩函数（torch.int32），M 为 (n,16) 小端 32bit 字；返回 4 个 (n,) int32。

    与 hashlib 逐字节对拍（selftest 含 0/55/56/63/64/119B 边界与随机消息）。
    """
    T = _MD5_GPU_T
    A, B, Cc, D = h0, h1, h2, h3
    K = _MD5_K
    S = _MD5_S
    for i in range(64):
        if i < 16:
            F = (B & Cc) | (~B & D)
            g = i
        elif i < 32:
            F = (D & B) | (~D & Cc)
            g = (5 * i + 1) % 16
        elif i < 48:
            F = B ^ Cc ^ D
            g = (3 * i + 5) % 16
        else:
            F = Cc ^ (B | (~D))
            g = (7 * i) % 16
        F = F + A + _i32(K[i]) + M[:, g]
        s = S[i]
        F = (F << s) | ((F >> (32 - s)) & ((1 << s) - 1))
        A, D, Cc, B = D, Cc, B, B + F
    return h0 + A, h1 + B, h2 + Cc, h3 + D


def _md5_gpu_iv(T, n):
    dev = _MD5_GPU_DEV
    return tuple(T.full((n,), _i32(v), dtype=T.int32, device=dev) for v in _MD5_IV)


def _md5_gpu_1block(words):
    T = _MD5_GPU_T
    h = _md5_gpu_iv(T, words.shape[0])
    return _md5_gpu_compress(words, *h)


def _md5_gpu_2block(w0, w1):
    T = _MD5_GPU_T
    h = _md5_gpu_iv(T, w0.shape[0])
    h = _md5_gpu_compress(w0, *h)
    return _md5_gpu_compress(w1, *h)


def _md5_gpu_plan(charset, max_len, limit):
    """判断是否走 GPU：返回 (chars, cbytes) 或 None（None = 用 CPU hashlib 路径）。"""
    if not _md5_gpu_backend():
        return None
    if not isinstance(charset, str) or not charset or max_len < 0:
        return None
    if max_len > _MD5_GPU_MAX_BYTES:
        return None
    chars = list(charset)
    try:
        cbytes = [c.encode('utf-8') for c in chars]
    except UnicodeEncodeError:          # 孤立代理项等异常字符交给 CPU 路径（与原行为一致）
        return None
    maxcb = max(len(b) for b in cbytes)
    if max_len * maxcb > _MD5_GPU_MAX_BYTES:
        return None                     # 超过 2 个 64B 块：CPU 路径（否则需通用多块内核）
    C = len(chars)
    space, pw = 0, 1
    for _ in range(max_len + 1):
        space += pw
        pw *= C
        if space > (1 << 62):           # 候选序号需放进 int64
            return None
    work = space if not limit else min(space, limit)
    if work < _MD5_GPU_MIN_WORK:        # 小空间 GPU 启动开销不划算：CPU 更快
        return None
    return chars, cbytes


def _md5_gpu_pad_1(buf, msg_len):
    """buf (n,64) uint8 已填 msg_len 字节；补 0x80 + 64bit 小端位长。"""
    buf[:, msg_len] = 0x80
    bits = msg_len * 8
    for k in range(8):
        buf[:, 56 + k] = (bits >> (8 * k)) & 0xFF


def _md5_gpu_chunk_general(tbl, digs, lens, msg_len, offs, n, L):
    """混合字符宽度的补齐（通用路径，跨 1~2 块）：返回 4 个 (n,) int32 摘要字。"""
    T = _MD5_GPU_T
    dev = _MD5_GPU_DEV
    nb = 1 if L * tbl['maxcb'] <= 55 else 2
    W = 64 if nb == 1 else 128
    vbuf = T.zeros((n, W), dtype=T.uint8, device=dev)
    rows = T.arange(n, device=dev)
    row_base = (rows * W).unsqueeze(1)
    for j in range(tbl['maxcb']):
        vals = tbl['cbj'][j][digs]
        pos = (row_base + offs + j)
        valid = j < lens
        idx = pos[valid]
        if idx.numel():
            vbuf.view(-1)[idx] = vals[valid]
    vbuf[rows, msg_len] = 0x80
    bits = msg_len * 8
    one = msg_len <= 55
    if nb == 1:
        for k in range(8):
            vbuf[:, 56 + k] = ((bits >> (8 * k)) & 0xFF).to(T.uint8)
        return _md5_gpu_1block(vbuf.view(T.int32))
    two = ~one
    for k in range(8):
        byte = ((bits >> (8 * k)) & 0xFF).to(T.uint8)
        if bool(one.any()):
            vbuf[rows[one], 56 + k] = byte[one]
        if bool(two.any()):
            vbuf[rows[two], 120 + k] = byte[two]
    h_first = _md5_gpu_compress(vbuf[:, :64].contiguous().view(T.int32),
                                *_md5_gpu_iv(T, n))
    h_final = _md5_gpu_compress(vbuf[:, 64:].contiguous().view(T.int32), *h_first)
    return tuple(T.where(one, h_first[t], h_final[t]) for t in range(4))


# GPU 路径按 charset 缓存的查表（进程内复用，避免每个 chunk 重建）
_md5_gpu_tables = {}


def _md5_gpu_tables_for(chars, cbytes):
    if _MD5_GPU_T is None and not _md5_gpu_backend():
        raise RuntimeError('GPU 后端不可用（需要 torch + CUDA）')
    key = tuple(chars)
    if key in _md5_gpu_tables:
        return _md5_gpu_tables[key]
    T = _MD5_GPU_T
    dev = _MD5_GPU_DEV
    lens = T.tensor([len(b) for b in cbytes], dtype=T.int64, device=dev)
    maxcb = max(len(b) for b in cbytes)
    cbj = [T.tensor([cb[j] if j < len(cb) else 0 for cb in cbytes],
                    dtype=T.uint8, device=dev) for j in range(maxcb)]
    flat = T.tensor([b for cb in cbytes for b in cb], dtype=T.uint8, device=dev)
    tbl = {'lens': lens, 'cbj': cbj, 'flat': flat, 'maxcb': maxcb,
           'uniform': maxcb if all(len(b) == maxcb for b in cbytes) else 0}
    _md5_gpu_tables.clear()          # 只缓存最近一种 charset，避免显存积累
    _md5_gpu_tables[key] = tbl
    return tbl


def _md5_gpu_crack(tgt, chars, cbytes, max_len, limit):
    """GPU 批处理爆破：与 itertools.product 枚举顺序一致，返回第一个命中。

    返回 (命中明文 bytes 或 None, 已尝试数, 耗时秒)，语义与 _md5_crack_cpu 完全相同。
    """
    if _MD5_GPU_T is None or _MD5_GPU_DEV is None:
        if not _md5_gpu_backend():
            raise RuntimeError('GPU 后端不可用（需要 torch + CUDA）')
    T = _MD5_GPU_T
    dev = _MD5_GPU_DEV
    t0 = time.time()
    C = len(chars)
    tbl = _md5_gpu_tables_for(chars, cbytes)
    uniform, maxcb = tbl['uniform'], tbl['maxcb']
    tgt_words = [T.tensor([_i32(int.from_bytes(tgt[i * 4:i * 4 + 4], 'little'))],
                          dtype=T.int32, device=dev) for i in range(4)]
    space, pw = 0, 1
    for _ in range(max_len + 1):
        space += pw
        pw *= C
    total = space if not limit else min(space, limit)
    processed = 0
    prefix = 0                       # 长度 L 之前的候选数（枚举序号基准）
    for L in range(max_len + 1):
        if processed >= total:
            break
        cnt = C ** L
        limit_L = min(cnt, total - processed)
        msg_len_u = L * uniform
        if uniform:
            nb = 1 if msg_len_u <= 55 else 2
            chunk = _MD5_GPU_CHUNK_1 if nb == 1 else _MD5_GPU_CHUNK_2
        else:
            chunk = _MD5_GPU_CHUNK_1 if L * maxcb <= 55 else _MD5_GPU_CHUNK_2
        off = 0
        while off < limit_L:
            n = min(chunk, limit_L - off)
            start = processed + off            # 全局枚举序号
            local = start - prefix             # 本长度内的序号（product 基数展开用）
            rem = T.arange(local, local + n, dtype=T.int64, device=dev)
            digs = T.empty((n, L), dtype=T.int64, device=dev)
            for pos in range(L - 1, -1, -1):   # 最后一位变化最快（与 itertools 一致）
                digs[:, pos] = rem % C
                rem = rem // C
            if uniform:
                if uniform == 1:
                    bytes2d = tbl['flat'][digs]
                else:
                    base = digs.reshape(-1) * uniform
                    idx = base.unsqueeze(1) + T.arange(uniform, dtype=T.int64, device=dev)
                    bytes2d = tbl['flat'][idx.reshape(-1)].reshape(n, L * uniform)
                if msg_len_u <= 55:
                    buf = T.zeros((n, 64), dtype=T.uint8, device=dev)
                    if msg_len_u:
                        buf[:, :msg_len_u] = bytes2d
                    _md5_gpu_pad_1(buf, msg_len_u)
                    h = _md5_gpu_1block(buf.view(T.int32))
                else:
                    buf0 = T.zeros((n, 64), dtype=T.uint8, device=dev)
                    buf1 = T.zeros((n, 64), dtype=T.uint8, device=dev)
                    cut = min(64, msg_len_u)
                    buf0[:, :cut] = bytes2d[:, :cut]
                    if msg_len_u > 64:
                        buf1[:, :msg_len_u - 64] = bytes2d[:, 64:]
                    if msg_len_u < 64:
                        buf0[:, msg_len_u] = 0x80
                    else:
                        buf1[:, msg_len_u - 64] = 0x80
                    bits = msg_len_u * 8
                    for k in range(8):
                        buf1[:, 56 + k] = (bits >> (8 * k)) & 0xFF
                    h = _md5_gpu_2block(buf0.view(T.int32), buf1.view(T.int32))
            else:
                lens = tbl['lens'][digs]
                msg_len = lens.sum(1)
                offs = lens.cumsum(1) - lens
                h = _md5_gpu_chunk_general(tbl, digs, lens, msg_len, offs, n, L)
            match = ((h[0] == tgt_words[0]) & (h[1] == tgt_words[1]) &
                     (h[2] == tgt_words[2]) & (h[3] == tgt_words[3]))
            hit_idx = int(match.nonzero()[0]) if bool(match.any()) else -1
            if hit_idx >= 0:
                g = local + hit_idx
                ds = [0] * L
                for pos in range(L - 1, -1, -1):
                    ds[pos] = g % C
                    g //= C
                hit = b''.join(cbytes[d] for d in ds)
                return hit, processed + off + hit_idx + 1, time.time() - t0
            off += n
        processed += limit_L
        prefix += cnt
    return None, processed, time.time() - t0


# ---------------------------------------------------------------- CPU / 分发
def _md5_crack_cpu(target_hex, charset, max_len, limit=None):
    """原有 hashlib CPU 路径（无 GPU / 小空间时使用，行为与原实现完全一致）。"""
    tgt = target_hex if isinstance(target_hex, (bytes, bytearray)) else bytes.fromhex(target_hex)
    tried = 0
    t0 = time.time()
    for L in range(0, max_len + 1):        # L=0：空口令也是合法候选
        for combo in itertools.product(charset, repeat=L):
            s = ''.join(combo).encode()
            tried += 1
            if hashlib.md5(s).digest() == tgt:
                return s, tried, time.time() - t0
            if limit and tried >= limit:
                return None, tried, time.time() - t0
    return None, tried, time.time() - t0


def md5_crack(target_hex, charset, max_len, limit=None):
    """暴力 MD5（长度 0 ≤ L ≤ max_len）。返回 (命中明文或 None, 已试次数, 耗时秒)。

    路径自动选择：torch-cuda 且有效候选数 ≥ _MD5_GPU_MIN_WORK 时走 GPU 批处理
    （枚举顺序/首个命中/limit 语义与 CPU 路径逐项一致）；否则用 hashlib CPU 路径。
    """
    tgt = bytes.fromhex(target_hex)
    plan = _md5_gpu_plan(charset, max_len, limit)
    if plan is not None:
        chars, cbytes = plan
        try:
            return _md5_gpu_crack(tgt, chars, cbytes, max_len, limit)
        except Exception as ex:        # 显存/驱动等运行期问题：回退 CPU，结果不受影响
            C.info(f'[md5] GPU 路径不可用（{type(ex).__name__}: {ex}），回退 CPU hashlib 路径')
    return _md5_crack_cpu(tgt, charset, max_len, limit)


# =====================================================================
# RSA 工具箱
# =====================================================================
def rsa_fermat(n, iters=1_000_000):
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    for _ in range(iters):
        b2 = a * a - n
        b = math.isqrt(b2)
        if b * b == b2:
            return a - b, a + b
        a += 1
    return None


def rsa_wiener(n, e):
    def cf(a, b):
        while b:
            q = a // b
            yield q
            a, b = b, a - q * b

    p0, p1, q0, q1 = 0, 1, 1, 0
    for k in cf(e, n):
        p0, p1 = p1, k * p1 + p0
        q0, q1 = q1, k * q1 + q0
        if p1 == 0 or q1 == 0:
            continue
        if (e * q1 - 1) % p1:
            continue
        phi = (e * q1 - 1) // p1
        s = n - phi + 1
        d_ = s * s - 4 * n
        if d_ < 0:
            continue
        r = math.isqrt(d_)
        if r * r == d_:
            return q1, (s + r) // 2
    return None


def rsa_common_modulus(n, e1, c1, e2, c2):
    """共模攻击：同一 m，两个 (e,c)。m = c1^a * c2^b (mod n)，a*e1+b*e2=1。"""
    g, a, b = _egcd(e1, e2)
    if g != 1:
        return None
    try:
        # Bézout 系数为负时，先把对应密文取模逆，指数转为正数（不能把指数置 0！）
        if a < 0:
            c1 = pow(c1, -1, n)
            a = -a
        if b < 0:
            c2 = pow(c2, -1, n)
            b = -b
        return (pow(c1, a, n) * pow(c2, b, n)) % n
    except ValueError:          # c 与 n 不互素，无法求逆
        return None


def _egcd(a, b):
    if b == 0:
        return a, 1, 0
    g, x, y = _egcd(b, a % b)
    return g, y, x - (a // b) * y


def rsa_broadcast(pairs, e):
    """低指数广播攻击：pairs = [(n_i, c_i)]，用 CRT 合并后开 e 次方。"""
    N = 1
    for n, _ in pairs:
        N *= n
    x = 0
    try:
        for n, c in pairs:
            Ni = N // n
            x = (x + c * Ni * pow(Ni, -1, n)) % N
    except ValueError:          # 模数之间不互素，CRT 不成立
        return None
    r = _iroot(x, e)            # 精确整数开方：float 版本在 m 超过 ~2^53 后误差巨大
    for cand in range(max(0, r - 2), r + 3):
        if cand ** e == x:
            return cand
    return None


def rsa_pollard_rho(n, max_iter=1_000_000):
    if n % 2 == 0:
        return 2
    for c in (1, 3, 5, 7):
        x = y = 2
        d = 1
        f = lambda v: (v * v + c) % n
        it = 0
        while d == 1 and it < max_iter:
            x = f(x); y = f(f(y))
            d = math.gcd(abs(x - y), n)
            it += 1
        if 1 < d < n:
            return d
    return None


def rsa_pm1(n, B=100000):
    """Pollard p-1：按素数幂 p^k (p^k ≤ B) 累乘指数，p-1 含小素数平方因子时也能成功。"""
    a = 2
    for p in _primes_upto(B):
        pk = p
        while pk * p <= B:
            pk *= p
        a = pow(a, pk, n)
        g = math.gcd(a - 1, n)
        if 1 < g < n:
            return g
    return None


def _primes_upto(n):
    sieve = bytearray([1]) * (n + 1)
    sieve[0:2] = b'\x00\x00'
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i::i] = bytearray(len(sieve[i * i::i]))
    return [i for i in range(2, n + 1) if sieve[i]]


def _rsa_verify(n, e, c, m):
    """校验 m 确实是密文 c 对应的明文（防止攻击误报把错误结果当成答案）。"""
    return m is not None and pow(m, e, n) == c % n


def rsa_attack(n, e, c, verbose=True, log=None):
    """按性价比顺序尝试多种攻击。返回 (方法, 明文或 None)。

    log: 诊断行回调（cmd_rsa 转发到 _diag，保证 --json/--quiet 下 stdout 干净）。
    """
    emit = log if log is not None else (print if verbose else None)
    if n < 4:
        return None, None
    if emit:
        emit(f'[rsa] n={n.bit_length()}bit  e={e}')
    # 1) n 有平方因子 / 小因子
    for p in _primes_upto(100000):
        if n % p == 0 and 1 < p < n:
            m = _decrypt_with_pq(n, e, c, p, n // p)
            if _rsa_verify(n, e, c, m):
                return 'small-factor', m
    if emit:
        emit('  small-factor: 无')
    # 2) Wiener
    w = rsa_wiener(n, e)
    if w:
        d = w[0]
        m = pow(c, d, n)
        if _rsa_verify(n, e, c, m):
            return 'wiener', m
    if emit:
        emit('  wiener: 无')
    # 3) Fermat（p,q 接近）
    f = rsa_fermat(n, 200000)
    if f and 1 < f[0] < n and 1 < f[1] < n:
        m = _decrypt_with_pq(n, e, c, f[0], f[1])
        if _rsa_verify(n, e, c, m):
            return 'fermat', m
    if emit:
        emit('  fermat(2e5): 无')
    # 4) Pollard rho
    r = rsa_pollard_rho(n)
    if r:
        m = _decrypt_with_pq(n, e, c, r, n // r)
        if _rsa_verify(n, e, c, m):
            return 'pollard-rho', m
    if emit:
        emit('  pollard-rho: 无')
    # 5) Pollard p-1
    r = rsa_pm1(n)
    if r:
        m = _decrypt_with_pq(n, e, c, r, n // r)
        if _rsa_verify(n, e, c, m):
            return 'pollard-p1', m
    if emit:
        emit('  pollard-p1: 无')
    return None, None


def _decrypt_with_pq(n, e, c, p, q):
    """已知因子 p,q 解出明文；非法 RSA 参数（p≤1 / e 与 φ 不互素）返回 None。"""
    if p <= 1 or q <= 1 or p * q != n:
        return None
    phi = p * (q - 1) if p == q else (p - 1) * (q - 1)   # n=p^2 时 φ=p(p-1)
    try:
        d = pow(e, -1, phi)
    except ValueError:
        return None
    return pow(c, d, n)


# =====================================================================
# 多层编码自动解码
# =====================================================================
_FIXED_DECODERS = ('hex', 'b64', 'b32', 'rot13', 'rot47', 'url', 'reversed')


def _apply_layer(data: bytes, name: str) -> bytes:
    """按名字应用单个解码器——BFS（_try_decoders）与 `encode --layers` 的单一真源。

    层名：hex / b64 / b32 / rot13 / rot47 / url / reversed / xor<kk>（kk 为十六进制单字节密钥）。
    无法应用或结果为空时抛 ValueError（调用方决定是跳过还是 rc=2）。
    """
    import base64
    import urllib.parse
    s = data.strip()
    if name == 'hex':
        if len(s) % 2 or not all(chr(b) in '0123456789abcdefABCDEF' for b in s):
            raise ValueError('不是偶数长度的纯十六进制')
        r = bytes.fromhex(s.decode())
    elif name == 'b64':
        r = base64.b64decode(s + b'=' * (-len(s) % 4))
    elif name == 'b32':
        r = base64.b32decode(s + b'=' * (-len(s) % 8), casefold=True)
    elif name == 'rot13':
        r = bytes([_rot13(b) for b in s])
    elif name == 'rot47':
        r = bytes([(33 + (b - 33 + 47) % 94) if 33 <= b <= 126 else b for b in s])
    elif name == 'url':
        r = urllib.parse.unquote_to_bytes(s)
    elif name == 'reversed':
        r = s[::-1]
    elif len(name) == 5 and name.startswith('xor'):
        r = bytes(b ^ int(name[3:], 16) for b in s)
    else:
        raise ValueError(f'未知解码器 {name!r}')
    if not r:
        raise ValueError('解码结果为空')
    return r


def _try_decoders(data: bytes):
    """返回 [(名字, 结果bytes)]"""
    out = []
    for name in _FIXED_DECODERS:
        try:
            out.append((name, _apply_layer(data, name)))
        except Exception:
            pass
    s = data.strip()
    # 单字节异或：只保留可打印率高且带 flag 特征的，按得分取前 8（避免淹没 BFS 前沿）
    xor_cands = []
    for k in range(1, 256):
        r = bytes(b ^ k for b in s)
        ratio = sum(32 <= c < 127 for c in r) / max(1, len(r))
        if ratio > 0.95:
            score = ratio * 10 + (8 if any(t in r for t in (b'{', b'}', b'_', b'flag')) else 0)
            xor_cands.append((score, k, r))
    xor_cands.sort(reverse=True)
    for _, k, r in xor_cands[:8]:
        out.append((f'xor{k:02x}', r))
    return out


def _rot13(b):
    if 65 <= b <= 90:
        return 65 + (b - 65 + 13) % 26
    if 97 <= b <= 122:
        return 97 + (b - 97 + 13) % 26
    return b


def _looks_flag(b):
    """判断 bytes 是否带 flag 特征：flag{ / CTF{ 大小写不敏感；项目专用前缀保持精确匹配。

    注意不能把所有前缀一起 lower() 后做子串匹配——如 `eai{` 会命中随机串 "kureai{"，
    造成 auto_decode 误报；因此专用前缀用原大小写。
    """
    low = b.lower()
    return b'flag{' in low or b'ctf{' in low or b'gylike{' in b or b'EAI{' in b


def auto_decode(data, max_depth=4, verbose=True, log=None, collect=None):
    """广度优先多层解码，优先返回像 flag 的结果。

    log: 诊断行回调（cmd_encode 用它转发到 _diag，避免 --json/--quiet 污染 stdout）。
    collect: 给定列表时追加全部候选 (路径, bytes)，且**不**因命中 flag 提前返回（`encode --all` 用）；
             返回值仍是第一个像 flag 的候选。
    自动判定只认 flag 特征（_looks_flag）：随机 token / PEM 这类"可打印但不像 flag"的结果会返回
    (None, None)——这是设计行为，兜底是 `--all`（看路径）与 `--layers`（按路径手动解）。
    """
    emit = log if log is not None else (print if verbose else None)
    frontier = [(data, [])]
    seen = {data}
    found = (None, None)
    for depth in range(max_depth):
        nxt = []
        for cur, path in frontier:
            if _looks_flag(cur) and found[0] is None:
                found = (cur, path)
            for name, res in _try_decoders(cur):
                if res in seen or len(res) == 0:
                    continue
                seen.add(res)
                p = path + [name]
                nxt.append((res, p))
                if collect is not None:
                    collect.append((p, res))
                if _looks_flag(res) and found[0] is None:
                    found = (res, p)
            if found[0] is not None and collect is None:
                return found
        if emit:
            emit(f'  depth {depth+1}: {len(nxt)} 个候选, 示例 {nxt[:3]}')
        frontier = nxt[:200]
    return found


# =====================================================================
# 子命令
# =====================================================================
def cmd_speck(a):
    """Speck 单块加解密（--data-hex 为 2*word_bits/8 字节，大端整数解释）。"""
    w = a.word_bits
    if a.key_words not in (2, 3, 4):
        _err(f'--key-words 只支持 2/3/4，收到 {a.key_words}')
    if a.rounds is None and (w, a.key_words) not in SPECK_ROUNDS:
        _err(f'不支持的参数组合 --word-bits {w} --key-words {a.key_words}'
             f'（NSA 规格为 16/4、32/3、32/4、64/2、64/3、64/4；自定义轮数请显式给 --rounds）')
    if a.rounds is not None and a.rounds < 1:
        _err(f'--rounds 必须 >= 1，收到 {a.rounds}')
    try:
        key = int(a.key_hex.replace(' ', ''), 16)
    except ValueError:
        _err(f'--key-hex 必须是十六进制字符串，收到 {a.key_hex!r}')
    try:
        data = int(a.data_hex.replace(' ', ''), 16)
    except ValueError:
        _err(f'--data-hex 必须是十六进制字符串，收到 {a.data_hex!r}')
    if key.bit_length() > w * a.key_words:
        _err(f'--key-hex 超过 {w}bit x {a.key_words} 词的密钥宽度')
    if data.bit_length() > 2 * w:
        _err(f'--data-hex 超过单块 {2 * w}bit 宽度')
    rounds = a.rounds
    if a.op == 'encrypt':
        out = speck_encrypt(data, key, word_bits=w, key_words=a.key_words, rounds=rounds)
    else:
        out = speck_decrypt(data, key, word_bits=w, key_words=a.key_words, rounds=rounds)
    if rounds is None:
        rounds = SPECK_ROUNDS.get((w, a.key_words), 27)
    nbytes = (2 * w) // 8
    text = (f'[speck/{a.op}] w={w} keys={a.key_words}  {out:0{nbytes*2}x}  '
            f'({out.to_bytes(nbytes, "big")!r})')
    C.emit({'event': 'result', 'kind': 'speck', 'op': a.op, 'word_bits': w,
            'key_words': a.key_words, 'rounds': rounds, 'block_hex': f'{out:0{nbytes*2}x}',
            'text': text})


def cmd_selftest(a):
    print(f'[backend] {G.BACKEND} {G.DEV}\n')
    fails = 0            # 任一 FAIL → 返回非零，供上层集成脚本判断

    # TEA 已知向量：pt(0,0), key(0,0,0,0) → 41ea3a0a 94baa940
    v0, v1 = tea_encrypt_block(0, 0, [0, 0, 0, 0])
    ok = (v0, v1) == (0x41EA3A0A, 0x94BAA940)
    print(f'[TEA 向量] {"PASS" if ok else "FAIL"}  {v0:08x} {v1:08x}')
    fails += not ok
    d0, d1 = tea_decrypt_block(v0, v1, [0, 0, 0, 0])
    ok = (d0, d1) == (0, 0)
    print(f'[TEA 往返] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # XTEA 往返
    k = [0x01234567, 0x89ABCDEF, 0xFEDCBA98, 0x76543210]
    e0, e1 = xtea_encrypt_block(0x12345678, 0x9ABCDEF0, k)
    b0, b1 = xtea_decrypt_block(e0, e1, k)
    ok = (b0, b1) == (0x12345678, 0x9ABCDEF0)
    print(f'[XTEA 往返] {"PASS" if ok else "FAIL"}  ct={e0:08x}{e1:08x}')
    fails += not ok

    # XXTEA 往返
    key = b'0123456789abcdef'
    msg = b'flag{xxtea_test}'
    ct = xxtea_encrypt(msg, key)
    pt = xxtea_decrypt(ct, key)[:len(msg)]
    ok = pt == msg
    print(f'[XXTEA 往返] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # Speck32/64 已知向量：key=1918 1110 0908 0100, pt=6574 694c → ct=a868 42f2
    ct = speck_encrypt(0x6574694C, 0x1918111009080100, word_bits=16, key_words=4)
    ok = ct == 0xA86842F2
    print(f'[Speck32/64 向量] {"PASS" if ok else "FAIL"}  {ct:08x}')
    fails += not ok

    # Speck64/128 已知向量：key=1b1a1918 13121110 0b0a0908 03020100,
    # pt=3b726574 7475432d → ct=8c6fa548 454e028b
    ct64 = speck_encrypt(0x3B7265747475432D, 0x1B1A1918131211100B0A090803020100,
                         word_bits=32, key_words=4)
    ok = ct64 == 0x8C6FA548454E028B
    print(f'[Speck64/128 向量] {"PASS" if ok else "FAIL"}  {ct64:016x}')
    fails += not ok

    # RC4 已知向量
    ok = rc4(b'Plaintext', b'Key') == bytes.fromhex('BBF316E8D940AF0AD3')
    print(f'[RC4 向量] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # LCG 恢复
    m = 2 ** 31 - 1; aa, cc, x = 1103515245, 12345, 42
    seq = []
    for _ in range(6):
        x = (aa * x + cc) % m
        seq.append(x)
    r = lcg_recover(seq, m)
    ok = r == (aa, cc)
    print(f'[LCG 恢复] {"PASS" if ok else "FAIL"}  a={r[0] if r else None} c={r[1] if r else None}')
    fails += not ok
    print(f'  预测下 3 个: {lcg_predict(seq, m, 3)}')

    # MD5
    ok = md5_batch([b'abc'])[0].hex() == '900150983cd24fb0d6963f7d28e17f72'
    print(f'[MD5 向量] {"PASS" if ok else "FAIL"}')
    fails += not ok
    t0 = time.time()
    hit, tried, dt = md5_crack(hashlib.md5(b'abc').hexdigest(), string.ascii_lowercase, 3)
    ok = hit == b"abc"
    print(f'[MD5 爆破] {"PASS" if ok else "FAIL"}  {tried} 次 / {dt:.3f}s')
    fails += not ok

    # MD5 GPU 批处理：内核与 CPU hashlib 路径逐项对拍（含 RFC1321 向量、多字节/混合 charset、
    # 0/55/56/63/64/119B 边界、重复字符首命中顺序、limit 语义）。
    # 无 CUDA 时 SKIP（不计数失败）；有 CUDA 时增量约 0.6~1s（首次 torch CUDA 内核/惰性导入）。
    has_cuda = _md5_gpu_backend()
    if not has_cuda:
        print('[MD5 GPU 对拍] SKIP  （无 CUDA，走 CPU hashlib 路径）')
    else:
        ok = True
        T = _MD5_GPU_T

        def _gpu_digests(msgs):
            """一批消息 -> GPU 摘要列表（按 1/2 块分批，单次内核调用/批，selftest 更快）。"""
            out = [None] * len(msgs)
            for nb in (1, 2):
                idxs = [i for i, m in enumerate(msgs)
                        if (len(m) <= 55) == (nb == 1)]
                if not idxs:
                    continue
                W = nb * 64
                buf = T.zeros((len(idxs), W), dtype=T.uint8, device=_MD5_GPU_DEV)
                for row, i in enumerate(idxs):
                    m = msgs[i]
                    if m:
                        buf[row, :len(m)] = T.tensor(list(m), dtype=T.uint8, device=_MD5_GPU_DEV)
                    buf[row, len(m)] = 0x80
                    bits = len(m) * 8
                    pos = 56 if nb == 1 else 120
                    for k in range(8):
                        buf[row, pos + k] = (bits >> (8 * k)) & 0xFF
                if nb == 1:
                    h = _md5_gpu_1block(buf.view(T.int32))
                else:
                    h = _md5_gpu_2block(buf[:, :64].contiguous().view(T.int32),
                                        buf[:, 64:].contiguous().view(T.int32))
                for row, i in enumerate(idxs):
                    out[i] = b''.join(int(h[t][row]).to_bytes(4, 'little', signed=True)
                                      for t in range(4))
            return out

        msgs = [b'', b'abc', b'ba', b'password', '中é'.encode(), 'é中'.encode(),
                b'\x00' * 7, b'\xff' * 32, b'a' * 55,
                b'a' * 56, b'b' * 63, b'c' * 64, b'd' * 119, bytes(range(56)),
                '中'.encode() * 30]
        gd = _gpu_digests(msgs)
        for m, g in zip(msgs, gd):
            if g != hashlib.md5(m).digest():
                ok = False
                print(f'  内核不一致 len={len(m)}: {g.hex()} vs {hashlib.md5(m).hexdigest()}')
        # RFC1321 向量（显式）
        if gd[0] != bytes.fromhex('d41d8cd98f00b204e9800998ecf8427e') or \
                gd[1] != bytes.fromhex('900150983cd24fb0d6963f7d28e17f72'):
            ok = False
            print('  RFC1321 向量不一致')
        # 爆破路径：枚举顺序/limit/多字节混合 charset/重复字符首命中
        for charset, ml, limit, probe in (('abc', 3, None, b'abc'),
                                          ('a中é', 2, None, '中é'.encode()),
                                          ('abcdef', 3, 7, b'~~~~~~~~'),
                                          ('aa', 2, None, b'a')):
            tgt = hashlib.md5(probe).digest()
            if probe == b'~~~~~~~~':
                pass                     # 未命中用例：目标就是任意不存在值
            cbytes = [x.encode('utf-8') for x in charset]
            g = _md5_gpu_crack(tgt, list(charset), cbytes, ml, limit)
            c = _md5_crack_cpu(tgt, charset, ml, limit)
            if (g[0], g[1]) != (c[0], c[1]) or (probe != b'~~~~~~~~' and g[0] != probe):
                ok = False
                print(f'  爆破不一致 charset={charset!r} limit={limit}: gpu={g[:2]} cpu={c[:2]}')
        # 自动选择条件：小空间/小 limit/超长消息回退 CPU；大空间走 GPU
        plan_ok = (_md5_gpu_plan('abc', 3, None) is None
                   and _md5_gpu_plan('abcdefghij', 7, None) is not None
                   and _md5_gpu_plan('abcdefghij', 12, 1000) is None
                   and _md5_gpu_plan('a', 200, None) is None)
        print(f'[MD5 GPU 对拍] {"PASS" if ok and plan_ok else "FAIL"}  '
              f'内核 {len(msgs)} 例 + 爆破 4 例 / 阈值回退 {"PASS" if plan_ok else "FAIL"}')
        fails += not (ok and plan_ok)

    # RSA：构造小密钥自测
    p, q = 1000003, 1000033
    n = p * q; e = 65537
    msg = 0x1234
    c = pow(msg, e, n)
    meth, dec = rsa_attack(n, e, c, verbose=False)
    ok = dec == msg
    print(f'[RSA 攻击] {"PASS" if ok else "FAIL"}  方法={meth}')
    fails += not ok

    # RSA 共模攻击（Bézout 系数 -1 的路径，旧实现返回错误结果）
    n_cm = 10007 * 1000033
    c1, c2 = pow(42, 3, n_cm), pow(42, 65537, n_cm)
    ok = rsa_common_modulus(n_cm, 3, c1, 65537, c2) == 42
    print(f'[RSA 共模] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # RSA 低指数广播（m 远大于 2^53，检验整数开方精度）
    m_bc = 0xC0FFEE
    pairs = [(10007 * 10009, 0), (10037 * 10039, 0), (10061 * 10067, 0)]
    pairs = [(ni, pow(m_bc, 3, ni)) for ni, _ in pairs]
    ok = rsa_broadcast(pairs, 3) == m_bc
    print(f'[RSA 广播] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # RSA p-1（p-1 = 2^15 * 94307 含素数幂，旧实现只累乘一次小素数会失败）
    p_pm1 = 2 ** 15 * 94307 + 1         # = 3090251777，素数
    ok = rsa_pm1(p_pm1 * 1000003) == p_pm1
    print(f'[RSA p-1 素数幂] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # 编码自动解码
    import base64
    payload = base64.b64encode(b'666c61677b7478747d')     # b64(hex(flag{...}))
    got, path = auto_decode(payload, verbose=False)
    ok = bool(got)
    print(f'[自动解码] {"PASS" if ok else "FAIL"}  路径={path} 结果={got[:24] if got else None}')
    fails += not ok

    # MD5 压缩函数（对拍 hashlib）
    ok = md5_of(b'abc').hex() == '900150983cd24fb0d6963f7d28e17f72'
    print(f'[MD5 压缩函数] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # 哈希长度扩展（MD5 / SHA-1）
    msg = b'user=guest&role=guest'
    g_md5 = hash_glue('md5', len(msg))
    ok = hash_extend('md5', len(msg), hashlib.md5(msg).hexdigest(), b'&role=admin')[1] == \
        hashlib.md5(msg + g_md5 + b'&role=admin').digest()
    print(f'[MD5 长度扩展] {"PASS" if ok else "FAIL"}')
    fails += not ok
    g_sha = hash_glue('sha1', len(msg))
    ok = hash_extend('sha1', len(msg), hashlib.sha1(msg).hexdigest(), b'&role=admin')[1] == \
        hashlib.sha1(msg + g_sha + b'&role=admin').digest()
    print(f'[SHA-1 长度扩展] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # Berlekamp-Massey：x^4 + x + 1 生成的序列，应还原 taps=[1,0,0,1,1]、L=4
    seq = [1, 0, 0, 0]
    for _ in range(40):
        seq.append(seq[-3] ^ seq[-4])
    taps, L, _pred = berlekamp_massey(''.join(str(b) for b in seq))
    ok = L == 4 and taps == [1, 0, 0, 1, 1]
    print(f'[Berlekamp-Massey] {"PASS" if ok else "FAIL"}  taps={taps} L={L}')
    fails += not ok

    # ECC：secp256k1 已知私钥 1337，区间内应搜到
    px, py = ecc_pub('secp256k1', 1337)
    ok = ecc_search('secp256k1', px, py, 1000, 500, jobs=1) == 1337
    print(f'[ECC 小私钥搜索] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # ZIP 爆破骨架：候选生成器正确 + 文件不存在时干净返回 None
    ok = (list(_gen_candidates('ab', 1, 2)) == [b'a', b'b', b'aa', b'ab', b'ba', b'bb']
          and _zip_try(('Z:/nonexistent.zip', b'x', 16)) is None)
    print(f'[ZIP 爆破骨架] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # ---------------------------------------------------------------- 新增回归（audit-ext）
    # Speck128 系列：NSA 官方 128/128 向量 + 128/192、128/256 往返（--word-bits 64 已放开）
    # 官方向量：key=0f0e0d0c0b0a0908 0706050403020100（K[1],K[0]）
    #          pt=6c61766975716520 7469206564616d20 → x/y 按论文词序，ct=a65d985179783265 7860fedf5c570d18
    key128 = 0x0F0E0D0C0B0A09080706050403020100
    pt128 = (0x6C61766975716520 << 64) | 0x7469206564616D20
    ct128 = speck_encrypt(pt128, key128, word_bits=64, key_words=2)
    ok = (ct128 == 0xA65D9851797832657860FEDF5C570D18
          and speck_decrypt(ct128, key128, word_bits=64, key_words=2) == pt128)
    print(f'[Speck128/128 向量] {"PASS" if ok else "FAIL"}  {ct128:032x}')
    fails += not ok
    ok = True
    for kw in (3, 4):
        kk = (1 << (64 * kw)) - 0x1234567890ABCDEF
        pp = pt128 ^ (kw << 64)
        cc = speck_encrypt(pp, kk, word_bits=64, key_words=kw)
        if speck_decrypt(cc, kk, word_bits=64, key_words=kw) != pp:
            ok = False
    print(f'[Speck128/192+256 往返] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # --json 契约：tea/speck/rc4/lcg/md5/rsa/encode 的 stdout 必须只有单行 JSON
    class _NS(argparse.Namespace):
        pass

    def _json_lines(fn):
        buf = io.StringIO()
        C.set_output(json_mode=True, quiet=False)
        try:
            with contextlib.redirect_stdout(buf):
                rcv = fn()
        finally:
            C.set_output(json_mode=False, quiet=False)
        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        return rcv, lines

    cases = [
        lambda: cmd_tea(_NS(mode='tea', op='encrypt', key_hex='00' * 16, data_hex='00' * 8)),
        lambda: cmd_speck(_NS(key_hex='1918111009080100', data_hex='6574694c', op='encrypt',
                              word_bits=16, key_words=4, rounds=None)),
        lambda: cmd_rc4(_NS(key_hex='4b6579', data_hex='506c61696e74657874')),
        lambda: cmd_lcg(_NS(mod='2**32', outs='1,2,3,4', predict=3)),
        lambda: cmd_md5(_NS(target=hashlib.md5(b'ab').hexdigest(), charset='ab', max_len=1)),
        lambda: cmd_rsa(_NS(n=str(1000003 * 1000033), e=65537,
                            c=str(pow(0x1234, 65537, 1000003 * 1000033)))),
        lambda: cmd_encode(_NS(data_hex=None, data='flag{json}')),
    ]
    objs = []
    ok = True
    for fn in cases:
        _, lines = _json_lines(fn)
        if len(lines) != 1:                     # 必须只有结果行，诊断行不得进 stdout
            ok = False
            continue
        try:
            o = json.loads(lines[0])
        except Exception:
            ok = False
            continue
        if 'kind' not in o or o.get('event') not in ('result', 'hit'):
            ok = False
        objs.append(o)
    print(f'[CLI --json 契约] {"PASS" if ok else "FAIL"}  {len(objs)}/7 条单行 JSON')
    fails += not ok

    # --quiet：诊断/进度行必须被抑制，只剩结果行
    buf = io.StringIO()
    C.set_output(json_mode=False, quiet=True)
    try:
        with contextlib.redirect_stdout(buf):
            cmd_encode(_NS(data_hex=None, data=base64.b64encode(b'666c61677b717d').decode()))
            cmd_rsa(_NS(n=str(1000003 * 1000033), e=65537,
                        c=str(pow(0x1234, 65537, 1000003 * 1000033))))
    finally:
        C.set_output(json_mode=False, quiet=False)
    qout = buf.getvalue()
    ok = 'depth' not in qout and 'small-factor' not in qout and 'flag' in qout and '明文 hex=1234' in qout
    print(f'[--quiet 抑制诊断] {"PASS" if ok else "FAIL"}')
    fails += not ok

    def _expect_rc2(fn):
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                fn()
        except SystemExit as ex:
            return ex.code == 2
        return False

    ok = (_expect_rc2(lambda: cmd_mdext(_NS(algo='md5', orig_len=23, digest_hex='zz',
                                            append_hex='')))
          and _expect_rc2(lambda: cmd_mdext(_NS(algo='md5', orig_len=23, digest_hex='aabb',
                                                append_hex='')))
          and _expect_rc2(lambda: cmd_mdext(_NS(algo='md5', orig_len=-1, digest_hex='00' * 16,
                                                append_hex='')))
          and _expect_rc2(lambda: cmd_mdext(_NS(algo='md5', orig_len=1 << 61,
                                                digest_hex='00' * 16, append_hex='')))
          and _expect_rc2(lambda: cmd_tea(_NS(mode='xxtea', op='decrypt', key_hex='00' * 16,
                                              data_hex='00' * 4)))
          and _expect_rc2(lambda: cmd_eccscan(_NS(pub_hex=None, px='1', py='1', start=-1,
                                                  count=1, curve='secp256k1', jobs=1))))
    print(f'[CLI 非法参数校验] {"PASS" if ok else "FAIL"}  mdext/xxtea/eccscan → rc=2')
    fails += not ok

    # eccscan 命中时命令返回值必须不是 int（否则 main 会把私钥当退出码）
    px, py = ecc_pub('secp256k1', 1337)
    buf = io.StringIO()
    C.set_output(json_mode=False, quiet=True)
    try:
        with contextlib.redirect_stdout(buf):
            rc_ecc = cmd_eccscan(_NS(pub_hex=None, px=str(px), py=str(py), start=1337,
                                     count=1, curve='secp256k1', jobs=1))
    finally:
        C.set_output(json_mode=False, quiet=False)
    ok = rc_ecc is None and 'k = 1337' in buf.getvalue()
    print(f'[eccscan 成功退出码] {"PASS" if ok else "FAIL"}  返回={rc_ecc!r}')
    fails += not ok

    # encode：大写 FLAG{} 也算 flag 特征；但不能把 "kureai{" 这类随机串误判成 flag
    got, path = auto_decode(base64.b64encode(b'FLAG{upper_case}'), verbose=False)
    ok = got == b'FLAG{upper_case}' and not _looks_flag(b'2 S|kureai{U~p{om2 Kci{d')
    print(f'[encode 大写 FLAG] {"PASS" if ok else "FAIL"}  路径={path}')
    fails += not ok

    # encode --layers / --all：自动判定只认 flag 特征，对随机 token 失明（CI/CD 掩码绕过的 rev|base64
    # 就是这种形态）；必须能 --all 看到路径、--layers 按路径手动解出来，坏层名干净 rc=2
    secret = b'xaab4x4Ot6TQHQFnK7BCEUUW'
    blob = base64.b64encode(secret[::-1]).decode()
    got_auto, _ = auto_decode(blob.encode(), verbose=False)
    _, jl = _json_lines(lambda: cmd_encode(_NS(data_hex=None, data=blob, layers='b64,reversed',
                                                all=False, depth=None, top=40)))
    o = json.loads(jl[0]) if len(jl) == 1 else {}
    ok_layers = o.get('result_hex') == secret.hex() and o.get('result_text') == secret.decode()
    _, jl2 = _json_lines(lambda: cmd_encode(_NS(data_hex=None, data=blob, layers=None,
                                                 all=True, depth=2, top=10)))
    o2 = json.loads(jl2[0]) if len(jl2) == 1 else {}
    paths = [c['path'] for c in o2.get('candidates', [])]
    ok_all = ['b64', 'reversed'] in paths and o2.get('found') is False and got_auto is None
    ok_bad = (_expect_rc2(lambda: cmd_encode(_NS(data_hex=None, data=blob, layers='b64,nope',
                                                 all=False, depth=None, top=40)))
              and _expect_rc2(lambda: cmd_encode(_NS(data_hex=None, data=blob, layers=None,
                                                     all=True, depth=9, top=10))))
    ok = ok_layers and ok_all and ok_bad
    print(f'[encode --layers/--all] {"PASS" if ok else "FAIL"}  auto={got_auto!r} '
          f'layers={ok_layers} all={ok_all} rc2={ok_bad}')
    fails += not ok

    # ECC 标量边界：负标量/零标量给干净异常，而不是静默算错或死循环
    ok = True
    for badk in (-1, 0):
        try:
            ecc_pub('secp256k1', badk)
            ok = False
        except ValueError:
            pass
    print(f'[ECC 标量边界] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # RSA 明文为 0 时仍要输出 1 字节 hex "00"（旧实现输出空串 "明文 hex="）
    n_rsa0 = 1000003 * 1000033
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cmd_rsa(_NS(n=str(n_rsa0), e=65537, c='0'))
    ok = '明文 hex=00' in buf.getvalue()
    print(f'[RSA 明文 0 输出] {"PASS" if ok else "FAIL"}')
    fails += not ok

    # zipbrute：非 zip / 未加密 zip 必须是干净 rc=2（不得静默"未命中"或误报口令）
    import zipfile
    with tempfile.TemporaryDirectory() as td:
        plain_zip = os.path.join(td, 'plain.zip')
        with zipfile.ZipFile(plain_zip, 'w') as zf:
            zf.writestr('a.txt', b'hello')
        notzip = os.path.join(td, 'notzip.bin')
        with open(notzip, 'wb') as fh:
            fh.write(b'GIF89a not a zip')
        wl = os.path.join(td, 'wl.txt')
        with open(wl, 'wb') as fh:
            fh.write(b'x\n')
        ok = (_expect_rc2(lambda: cmd_zipbrute(_NS(zip=notzip, wordlist=wl, charset=None,
                                                   min_len=1, max_len=1, jobs=1,
                                                   max_bytes=1 << 20)))
              and _expect_rc2(lambda: cmd_zipbrute(_NS(zip=plain_zip, wordlist=wl, charset=None,
                                                       min_len=1, max_len=1, jobs=1,
                                                       max_bytes=1 << 20))))
    print(f'[zipbrute 输入校验] {"PASS" if ok else "FAIL"}  非zip/未加密 → rc=2')
    fails += not ok
    return fails


# =====================================================================
# 8. 哈希长度扩展（MD5 / SHA-1）
# =====================================================================
_MASK32 = 0xFFFFFFFF
_MD5_K = [int(abs(math.sin(i + 1)) * (1 << 32)) & _MASK32 for i in range(64)]
_MD5_S = ([7, 12, 17, 22] * 4) + ([5, 9, 14, 20] * 4) + ([4, 11, 16, 23] * 4) + ([6, 10, 15, 21] * 4)
_MD5_IV = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476]
_SHA1_IV = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0]
HASH_IV = {'md5': _MD5_IV, 'sha1': _SHA1_IV}


def _rol32(x, n):
    x &= _MASK32
    return ((x << n) | (x >> (32 - n))) & _MASK32


def _md5_compress(state, block):
    """MD5 压缩函数：state 是 4 个 32bit word，block 是 64 字节。"""
    M = [int.from_bytes(block[i * 4:i * 4 + 4], 'little') for i in range(16)]
    A, B, C, D = state
    for i in range(64):
        if i < 16:
            F = (B & C) | (~B & _MASK32 & D)
            g = i
        elif i < 32:
            F = (D & B) | (~D & _MASK32 & C)
            g = (5 * i + 1) % 16
        elif i < 48:
            F = B ^ C ^ D
            g = (3 * i + 5) % 16
        else:
            F = C ^ (B | (~D & _MASK32))
            g = (7 * i) % 16
        F = (F + A + _MD5_K[i] + M[g]) & _MASK32
        A, D, C = D, C, B
        B = (B + _rol32(F, _MD5_S[i])) & _MASK32
    return [(state[0] + A) & _MASK32, (state[1] + B) & _MASK32,
            (state[2] + C) & _MASK32, (state[3] + D) & _MASK32]


def _sha1_compress(state, block):
    """SHA-1 压缩函数：state 是 5 个 32bit word，block 是 64 字节。"""
    w = [int.from_bytes(block[i * 4:i * 4 + 4], 'big') for i in range(16)] + [0] * 64
    for i in range(16, 80):
        w[i] = _rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1)
    a, b, c, d, e = state
    for i in range(80):
        if i < 20:
            f, k = (b & c) | (~b & _MASK32 & d), 0x5A827999
        elif i < 40:
            f, k = b ^ c ^ d, 0x6ED9EBA1
        elif i < 60:
            f, k = (b & c) | (b & d) | (c & d), 0x8F1BBCDC
        else:
            f, k = b ^ c ^ d, 0xCA62C1D6
        tmp = (_rol32(a, 5) + f + e + k + w[i]) & _MASK32
        e, d, c, b, a = d, c, _rol32(b, 30), a, tmp
    return [(state[0] + a) & _MASK32, (state[1] + b) & _MASK32, (state[2] + c) & _MASK32,
            (state[3] + d) & _MASK32, (state[4] + e) & _MASK32]


def hash_glue(algo, orig_len):
    """原消息在长度 orig_len 时会补上去的 glue padding（不含消息本身）。"""
    pad = b'\x80' + b'\x00' * ((56 - (orig_len + 1) % 64) % 64)
    bits = (orig_len * 8) & 0xFFFFFFFFFFFFFFFF
    return pad + (bits.to_bytes(8, 'little') if algo == 'md5' else bits.to_bytes(8, 'big'))


def hash_extend(algo, orig_len, digest_hex, append):
    """长度扩展：由 (原长度, 原摘要) 直接算出 (glue, append) 之后的新摘要。

    返回 (glue_bytes, new_digest_bytes)；伪造消息 = 原消息 || glue || append。
    """
    algo = algo.lower()
    if algo not in HASH_IV:
        raise ValueError(f"algo 只能是 md5 或 sha1，收到 {algo!r}")
    digest = bytes.fromhex(digest_hex)
    want = 16 if algo == 'md5' else 20
    if len(digest) != want:
        raise ValueError(f'{algo} 摘要必须 {want} 字节，收到 {len(digest)} 字节')
    order = 'little' if algo == 'md5' else 'big'
    state = [int.from_bytes(digest[i * 4:i * 4 + 4], order) for i in range(len(digest) // 4)]
    compress = _md5_compress if algo == 'md5' else _sha1_compress
    glue = hash_glue(algo, orig_len)
    total = orig_len + len(glue) + len(append)
    tail = append + hash_glue(algo, total)
    if len(tail) % 64:
        raise AssertionError('padding 异常')
    for off in range(0, len(tail), 64):
        state = compress(state, tail[off:off + 64])
    out = b''.join(x.to_bytes(4, order) for x in state)
    return glue, out


def md5_of(data):
    """纯 Python MD5（用于自测对拍；正式使用请用 hashlib）。"""
    state = list(_MD5_IV)
    full = data + hash_glue('md5', len(data))
    for off in range(0, len(full), 64):
        state = _md5_compress(state, full[off:off + 64])
    return b''.join(x.to_bytes(4, 'little') for x in state)


# =====================================================================
# 9. Berlekamp-Massey（由输出比特反推 LFSR）
# =====================================================================
def berlekamp_massey(bits):
    """返回 (多项式系数 taps, 线性复杂度 L, 预测的下 32 位)。

    bits 只含 0/1；taps 是 [1, c1, c2, ...] 形式（tap 从 1 开始，对应 b[n] = Σ c_i·b[n-i]）。
    """
    s = [int(b) & 1 for b in bits]
    n = len(s)
    if n == 0:
        raise ValueError('比特串不能为空')
    c = [1] + [0] * n
    b = [1] + [0] * n
    L, m = 0, -1
    for i in range(n):
        d = s[i]
        for j in range(1, L + 1):
            d ^= c[j] & s[i - j]
        if d:
            t = c[:]
            shift = i - m
            for j in range(n - shift + 1):
                c[j + shift] ^= b[j]
            if L <= i // 2:
                L = i + 1 - L
                m = i
                b = t
        if L > 0 and all(x == 0 for x in c[L + 1:]):
            pass
    taps = [1] + c[1:L + 1]
    # 用求出的递推式预测后 32 位
    seq = s[:]
    pred = []
    for _ in range(32):
        v = 0
        for j in range(1, L + 1):
            v ^= taps[j] & seq[len(seq) - j]
        pred.append(v)
        seq.append(v)
    return taps, L, ''.join(str(x) for x in pred)


# =====================================================================
# 10. ZIP 口令爆破（多进程）
# =====================================================================
def _zip_try(args):
    path, cand, max_bytes = args
    import zipfile
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if not n.endswith('/')]
            if not names:
                return None
            with zf.open(names[0], pwd=cand) as fh:
                fh.read(max_bytes)
        return cand
    except (RuntimeError, zipfile.BadZipFile, OSError, NotImplementedError):
        return None


def zip_brute(path, candidates, jobs=1, max_bytes=1 << 20, chunk=256):
    """对 zip 第一个文件试口令；candidates 是可迭代的 bytes 序列。找到返回口令。"""
    if jobs <= 1:                                   # 单进程：不起 Pool（Windows 上 spawn 开销很大）
        for cand in candidates:
            if _zip_try((path, cand, max_bytes)) is not None:
                return cand
        return None
    import multiprocessing as mp
    batch = []
    with mp.Pool(max(1, jobs)) as pool:
        for cand in candidates:
            batch.append((path, cand, max_bytes))
            if len(batch) >= chunk:
                for hit in pool.imap_unordered(_zip_try, batch, chunksize=8):
                    if hit is not None:
                        pool.terminate()
                        return hit
                batch = []
        if batch:
            for hit in pool.imap_unordered(_zip_try, batch, chunksize=8):
                if hit is not None:
                    pool.terminate()
                    return hit
    return None


# =====================================================================
# 11. ECC 小私钥搜索（Jacobian 混合加法，无逆元）
# =====================================================================
def _jac_double(X, Y, Z, p, a):
    if Y == 0 or Z == 0:
        return 0, 1, 0
    YY = Y * Y % p
    S = 4 * X * YY % p
    Z2 = Z * Z % p
    M = (3 * X * X + a * Z2 % p * Z2) % p
    X3 = (M * M - 2 * S) % p
    Y3 = (M * (S - X3) - 8 * YY * YY) % p
    Z3 = 2 * Y * Z % p
    return X3, Y3, Z3


def _jac_add_affine(X1, Y1, Z1, x2, y2, p, a):
    if Z1 == 0:
        return x2, y2, 1
    Z1Z1 = Z1 * Z1 % p
    U2 = x2 * Z1Z1 % p
    S2 = y2 * Z1Z1 % p * Z1 % p
    H = (U2 - X1) % p
    r = (S2 - Y1) % p
    if H == 0:
        if r == 0:
            return _jac_double(X1, Y1, Z1, p, a)
        return 0, 1, 0
    HH = H * H % p
    HHH = H * HH % p
    V = X1 * HH % p
    X3 = (r * r - HHH - 2 * V) % p
    Y3 = (r * (V - X3) - Y1 * HHH) % p
    Z3 = Z1 * H % p
    return X3, Y3, Z3


def _ec_affine_add(P, Q, p, a):
    """仿射点加法（含逆元，仅用于一次性 k·G 计算）。"""
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 + a) * pow(2 * y1 % p, -1, p) % p
    else:
        lam = (y2 - y1) * pow((x2 - x1) % p, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return x3, (lam * (x1 - x3) - y1) % p


def _ec_base_mul(k, p, a, gx, gy):
    """k·G → Jacobian (X, Y, Z)（一次性标量乘，内部用仿射 + 逆元，最多 ~256 步）。

    标量按整数直接展开：不能 `k %= p`（群阶 n ≠ 域素数 p，按 p 归约会算错 k≥p 的点），
    也不接受负数（负标量会让 while 永不结束）。
    """
    if k < 0:
        raise ValueError('ECC 标量必须 >= 0')
    G = (gx, gy)
    R = None
    add = G
    while k:
        if k & 1:
            R = _ec_affine_add(R, add, p, a)
        add = _ec_affine_add(add, add, p, a)
        k >>= 1
    if R is None:
        return 0, 1, 0
    return R[0], R[1], 1


def _ecc_worker(job):
    """在一个小片内顺序搜索：返回命中的 k 或 None。"""
    curve, lo, cnt, tx, ty = job
    c = CURVES[curve]
    p, a = c['p'], c['a']
    X, Y, Z = _ec_base_mul(lo, p, a, c['gx'], c['gy'])
    for i in range(cnt):
        if Z:
            Z2 = Z * Z % p
            if X == tx * Z2 % p and Y == ty * Z2 % p * Z % p:
                return lo + i
        X, Y, Z = _jac_add_affine(X, Y, Z, c['gx'], c['gy'], p, a)
    return None


def ecc_search(curve, tx, ty, start, count, jobs=1, chunk=20000):
    """在 [start, start+count) 里找 k 使 k·G == (tx, ty)。"""
    import multiprocessing as mp
    if jobs <= 1:
        return _ecc_worker((curve, start, count, tx, ty))
    per = max(1, count // (jobs * 4))
    jobs_list = []
    k = start
    end = start + count
    while k < end:
        n = min(per, end - k)
        jobs_list.append((curve, k, n, tx, ty))
        k += n
    with mp.Pool(jobs) as pool:
        for hit in pool.imap_unordered(_ecc_worker, jobs_list):
            if hit is not None:
                pool.terminate()
                return hit
    return None


def ecc_pub(curve, k):
    """k·G 的仿射坐标（自测/构造用）。"""
    if k < 0:
        raise ValueError('ECC 私钥 k 必须 >= 0')
    c = CURVES[curve]
    p = c['p']
    X, Y, Z = _ec_base_mul(k, p, c['a'], c['gx'], c['gy'])
    if Z == 0:
        raise ValueError('k=0 对应无穷远点，没有仿射公钥坐标')
    zi = pow(Z, -1, p)
    return X * zi * zi % p, Y * zi * zi % p * zi % p


def cmd_mdext(a):
    """哈希长度扩展：已知 (原长度, 原摘要)，构造 原消息||glue||append 的合法摘要。"""
    append = _hex_arg(a.append_hex, '--append-hex') if a.append_hex else b''
    # 原长度必须是 [0, 2^61-1]：负数会让 64bit 位长回绕，>=2^61 会让 bit_len 溢出 64 位，
    # 两者都会静默产出错误的 glue/new_digest（旧实现直接接受，属静默错误结果）。
    if a.orig_len < 0:
        _err(f'--orig-len 不能为负，收到 {a.orig_len}')
    if a.orig_len >= (1 << 61):
        _err(f'--orig-len 必须 < 2^61（64bit 长度字段上限），收到 {a.orig_len}')
    try:
        digest = bytes.fromhex(str(a.digest_hex).strip())
    except ValueError:
        _err(f'--digest-hex 必须是十六进制字符串，收到 {a.digest_hex!r}')
    want = 16 if a.algo == 'md5' else 20
    if len(digest) != want:
        _err(f'{a.algo} 摘要必须 {want} 字节（{want * 2} 个 hex 字符），'
             f'收到 {len(digest)} 字节')
    glue, new = hash_extend(a.algo, a.orig_len, digest.hex(), append)
    C.emit({'event': 'result', 'kind': 'mdext', 'algo': a.algo, 'orig_len': a.orig_len,
            'glue': glue.hex(), 'tail': (glue + append).hex(), 'new_digest': new.hex(),
            'forged_len': a.orig_len + len(glue) + len(append),
            'text': f'[mdext/{a.algo}] 原长度 {a.orig_len} B，追加 {len(append)} B\n'
                    f'  glue        = {glue.hex()}\n'
                    f'  tail        = {(glue + append).hex()}\n'
                    f'  new_digest  = {new.hex()}\n'
                    f'  forged_len  = {a.orig_len + len(glue) + len(append)}'})
    return new.hex()


def cmd_bm(a):
    """Berlekamp-Massey：由输出比特反推 LFSR 多项式与线性复杂度。"""
    bits = a.bits.strip()
    if not bits or set(bits) - set('01'):
        return _err('--bits 只能是 0/1 组成的比特串')
    taps, L, pred = berlekamp_massey(bits)
    C.emit({'event': 'result', 'kind': 'bm', 'bits': len(bits), 'linear_complexity': L,
            'taps': taps, 'next32': pred,
            'text': f'[bm] 输入 {len(bits)} 位，线性复杂度 L={L}\n'
                    f'  taps = {taps}   （b[n] = Σ c_i·b[n-i]，tap 从 1 开始）\n'
                    f'  预测下 32 位 = {pred}'})
    return taps


def _gen_candidates(charset, min_len, max_len):
    for n in range(min_len, max_len + 1):
        for tup in itertools.product(charset, repeat=n):
            yield ''.join(tup).encode()


def _zip_first_entry(path):
    """探测 zip 第一个非目录条目：返回 (name, encrypted)；没有文件条目返回 (None, False)。

    非法 zip 抛 zipfile.BadZipFile。cmd_zipbrute 用它把「非 zip / 未加密 zip」变成
    干净的输入错误，而不是静默「未命中」或把第一个候选误报成口令。
    """
    import zipfile
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if not n.endswith('/')]
        if not names:
            return None, False
        info = zf.getinfo(names[0])
        return names[0], bool(info.flag_bits & 0x1)


def cmd_zipbrute(a):
    """ZIP 口令爆破：字典或字符集掩码。"""
    if not os.path.exists(a.zip):
        return _err(f'找不到 zip 文件: {a.zip}')
    import zipfile
    try:
        first, encrypted = _zip_first_entry(a.zip)
    except zipfile.BadZipFile:
        return _err(f'不是有效的 zip 文件（无法解析）: {a.zip}')
    except OSError as ex:
        return _err(f'zip 文件无法读取: {a.zip}（{ex}）')
    if first is None:
        return _err(f'zip 中没有文件条目（只有目录或为空），无法爆破: {a.zip}')
    if not encrypted:
        return _err(f'第一个条目未加密（无需口令爆破，任一口令都会"成功"）: {first}')
    if a.wordlist:
        if not os.path.exists(a.wordlist):
            return _err(f'找不到字典文件: {a.wordlist}')

        def cands():
            with open(a.wordlist, 'rb') as fh:
                for line in fh:
                    c = line.rstrip(b'\r\n')
                    if c and not c.startswith(b'#'):
                        yield c
    else:
        if not a.charset:
            return _err('需要 --wordlist，或给 --charset 做掩码爆破')
        if a.min_len < 1 or a.max_len < a.min_len:
            return _err(f'长度区间非法：min={a.min_len} max={a.max_len}')

        def cands():
            yield from _gen_candidates(a.charset, a.min_len, a.max_len)

    t0 = time.time()
    got = zip_brute(a.zip, cands(), jobs=a.jobs, max_bytes=a.max_bytes)
    dt = time.time() - t0
    if got is None:
        C.emit({'event': 'result', 'kind': 'zipbrute', 'found': False,
                'text': f'[zipbrute] 未命中（{dt:.2f}s）'})
        return None
    try:
        shown = got.decode('utf-8')
    except UnicodeDecodeError:
        shown = got.decode('latin-1')
    C.emit({'event': 'hit', 'kind': 'zipbrute', 'found': True, 'password': shown,
            'elapsed': round(dt, 3),
            'text': f'[zipbrute] ★ 口令 = {shown!r}  （{dt:.2f}s）'})
    return None


def cmd_eccscan(a):
    """ECC 小私钥搜索：在指定区间内找 k 使 k·G 等于给定公钥。"""
    if a.pub_hex:
        raw = _hex_arg(a.pub_hex, '--pub-hex')
        if len(raw) != 65 or raw[0] != 4:
            return _err(f'--pub-hex 需 65 字节未压缩公钥（04||x||y），收到 {len(raw)} 字节')
        tx = int.from_bytes(raw[1:33], 'big')
        ty = int.from_bytes(raw[33:65], 'big')
    elif a.px and a.py:
        tx, ty = _parse_int(a.px), _parse_int(a.py)
    else:
        return _err('需要 --pub-hex，或同时给 --px/--py')
    if a.count <= 0:
        return _err('--count 必须 > 0')
    if a.start < 0:
        return _err(f'--start（起始私钥）必须 >= 0，收到 {a.start}')
    curve = a.curve
    if curve not in CURVES:
        return _err(f'未知曲线 {curve}；可选: {", ".join(CURVES)}')
    t0 = time.time()
    k = ecc_search(curve, tx, ty, a.start, a.count, jobs=a.jobs)
    dt = time.time() - t0
    rate = a.count / max(dt, 1e-9)
    C.info(f'[eccscan] {curve}  搜索 [{a.start}, {a.start + a.count})  '
           f'{dt:.2f}s  {rate/1e3:.0f} K/s')
    if k is None:
        C.emit({'event': 'result', 'kind': 'eccscan', 'curve': curve, 'found': False,
                'scanned': a.count, 'text': '  未命中'})
        return None
    C.emit({'event': 'hit', 'kind': 'eccscan', 'curve': curve, 'private_key': k,
            'private_key_hex': hex(k), 'text': f'  ★ 私钥 k = {k}  (0x{k:x})'})
    return None                       # 关键：命中不能返回 int，否则 main 会把它当退出码


def cmd_tea(a):
    data = _hex_arg(a.data_hex, '--data-hex')
    key = _hex_arg(a.key_hex, '--key-hex')
    if len(key) != 16:
        _err(f'--key-hex 必须是 16 字节（128 位）密钥，收到 {len(key)} 字节')
    if a.mode in ('tea', 'xtea'):
        if len(data) % 8:
            _err(f'{a.mode.upper()} 的 --data-hex 必须是 8 字节块的整数倍，收到 {len(data)} 字节')
    else:                               # xxtea：加密自动按 4 字节补齐，解密要求密文合法
        if a.op == 'decrypt':
            if len(data) % 4:
                _err(f'XXTEA 的 --data-hex 必须是 4 字节的整数倍，收到 {len(data)} 字节')
            if len(data) < 8:
                _err(f'XXTEA 密文至少 8 字节，收到 {len(data)} 字节')
    k = [int(x) for x in np.frombuffer(key, dtype='<u4')]   # 必须转 Python int
    if a.mode == 'tea':
        f = tea_encrypt_block if a.op == 'encrypt' else tea_decrypt_block
    elif a.mode == 'xtea':
        f = xtea_encrypt_block if a.op == 'encrypt' else xtea_decrypt_block
    else:
        out = xxtea_encrypt(data, key) if a.op == 'encrypt' else xxtea_decrypt(data, key)
        text = f'[{a.mode} {a.op}] {out.hex()}'
        C.emit({'event': 'result', 'kind': 'tea', 'mode': a.mode, 'op': a.op,
                'data_hex': out.hex(), 'text': text})
        return
    out = bytearray()
    for i in range(0, len(data) - 7, 8):
        v0, v1 = int.from_bytes(data[i:i + 4], 'little'), int.from_bytes(data[i + 4:i + 8], 'little')
        r0, r1 = f(v0, v1, k)
        out += r0.to_bytes(4, 'little') + r1.to_bytes(4, 'little')
    text = f'[{a.mode} {a.op}] {bytes(out).hex()}'
    C.emit({'event': 'result', 'kind': 'tea', 'mode': a.mode, 'op': a.op,
            'data_hex': bytes(out).hex(), 'text': text})


def cmd_rc4(a):
    key = _hex_arg(a.key_hex, '--key-hex')
    data = _hex_arg(a.data_hex, '--data-hex')
    if not key:
        _err('--key-hex 不能为空（RC4 密钥长度 1..256 字节）')
    if len(key) > 256:
        _err(f'--key-hex 最长 256 字节，收到 {len(key)} 字节')
    out = rc4(data, key)
    C.emit({'event': 'result', 'kind': 'rc4', 'data_hex': out.hex(),
            'text': f'[rc4] {out.hex()}'})


def cmd_lcg(a):
    try:
        mod = _parse_mod(a.mod)
    except ValueError as ex:
        _err(str(ex))
    if mod < 2:
        _err(f'--mod 必须 >= 2，收到 {mod}')
    xs = []
    for part in str(a.outs).split(','):
        part = part.strip()
        if not part:
            continue
        try:
            xs.append(_parse_int(part))
        except ValueError as ex:
            _err(f'--outs 解析失败: {ex}')
    if len(xs) < 3:
        _err(f'--outs 至少需要 3 个连续输出，收到 {len(xs)} 个')
    if a.predict < 0:
        _err(f'--predict 不能为负，收到 {a.predict}')
    xs = [x % mod for x in xs]          # C 的有符号打印也能正确当余数处理
    r = lcg_recover(xs, mod)
    pred = lcg_predict(xs, mod, a.predict) if r else None
    text = f'[lcg] 恢复: a={r[0] if r else None} c={r[1] if r else None}'
    if r:
        text += f'\n  预测 {a.predict} 个: {pred}'
    C.emit({'event': 'result', 'kind': 'lcg', 'mod': mod,
            'a': r[0] if r else None, 'c': r[1] if r else None,
            'predict': pred, 'text': text})


def cmd_md5(a):
    tgt = str(a.target).strip().replace(' ', '')
    if len(tgt) != 32 or any(ch not in string.hexdigits for ch in tgt):
        _err(f'--target 必须是 32 个十六进制字符的 MD5 值，收到 {a.target!r}')
    if a.max_len < 0:
        _err(f'--max-len 不能为负，收到 {a.max_len}')
    hit, tried, dt = md5_crack(tgt, a.charset, a.max_len)
    shown = '命中: ' + repr(hit) if hit is not None else '未命中'
    if hit is not None:
        C.emit({'event': 'hit', 'kind': 'md5', 'found': True, 'password_hex': hit.hex(),
                'tried': tried, 'elapsed': round(dt, 3),
                'text': f'[md5] 尝试 {tried:,} 次 / {dt:.2f}s  {shown}'})
    else:
        C.emit({'event': 'result', 'kind': 'md5', 'found': False, 'tried': tried,
                'elapsed': round(dt, 3),
                'text': f'[md5] 尝试 {tried:,} 次 / {dt:.2f}s  {shown}'})


def _parse_int(s):
    """解析十进制/0x 前缀/纯 hex 字符串。"""
    raw = str(s).strip()
    s = raw.replace('_', '').replace(' ', '')
    neg = s.startswith('-')
    if neg:
        s = s[1:]
    try:
        if not s:
            raise ValueError
        if s.lower().startswith('0x'):
            v = int(s[2:], 16)
        elif all(c in '0123456789' for c in s):
            v = int(s, 10)
        elif all(c in '0123456789abcdefABCDEF' for c in s):
            v = int(s, 16)
        else:
            raise ValueError
    except ValueError:
        raise ValueError(f'无法解析整数: {raw!r}') from None
    return -v if neg else v


def cmd_rsa(a):
    try:
        n = _parse_int(a.n)
        c = _parse_int(a.c)
    except ValueError as ex:
        _err(str(ex))
    if n < 3:
        _err(f'--n 必须是 >= 3 的整数（RSA 模数），收到 {n}')
    if a.e < 3 or a.e % 2 == 0:
        _err(f'--e 必须是 >= 3 的奇数（RSA 公开指数），收到 {a.e}')
    if c < 0:
        _err(f'--c 不能为负，收到 {c}')
    steps = []                          # 攻击过程诊断行：--json 不进 stdout；--quiet 抑制
    meth, dec = rsa_attack(n, a.e, c, verbose=False, log=steps.append)
    for line in steps:
        _diag(line)
    if dec is not None:
        nb = max(1, (dec.bit_length() + 7) // 8)     # m=0 也要给 1 字节 "00"，不能输出空 hex
        b = dec.to_bytes(nb, 'big')
        text = f'  ★ 方法={meth}  明文 hex={b.hex()}  文本={b!r}'
        C.emit({'event': 'hit', 'kind': 'rsa', 'n_bits': n.bit_length(), 'e': a.e,
                'method': meth, 'plaintext_hex': b.hex(), 'verified': True,
                'steps': steps, 'text': text})
    else:
        text = '  未攻破（试试共模/广播/Coppersmith）'
        C.emit({'event': 'result', 'kind': 'rsa', 'n_bits': n.bit_length(), 'e': a.e,
                'method': None, 'plaintext_hex': None, 'verified': False,
                'steps': steps, 'text': text})


def _printable_ratio(b):
    return sum(32 <= c < 127 or c in (9, 10, 13) for c in b) / max(1, len(b))


def _encode_layers(a, data):
    """`--layers`：按给定路径手动解码——自动判定对随机 token / PEM 失明时的兜底。"""
    cur, trail = data, []
    for name in [x.strip() for x in a.layers.split(',') if x.strip()]:
        try:
            cur = _apply_layer(cur, name)
        except Exception as exc:                      # noqa: BLE001  —— 任何一层失败都是干净的 rc=2
            _err(f'--layers 第 {len(trail) + 1} 层 {name!r} 无法应用：{exc}'
                 f'（可用：hex/b64/b32/rot13/rot47/url/reversed/xor<kk>）')
        trail.append(name)
    text = cur.decode('utf-8', 'replace') if _printable_ratio(cur) >= 0.9 else None
    found = _looks_flag(cur)
    result = f'\n[decode] 路径={trail}\n  结果={cur!r}' + (f'\n  文本={text!r}' if text is not None else '')
    C.emit({'event': 'hit' if found else 'result', 'kind': 'encode', 'found': found, 'path': trail,
            'result_hex': cur.hex(), 'result_text': text, 'text': result})


def _encode_all(a, data):
    """`--all`：枚举全部候选及其路径（不因命中 flag 提前停止），供人工/程序挑选后再用 `--layers` 精确解码。"""
    depth = a.depth if a.depth is not None else 3
    cands = []
    found, found_path = auto_decode(data, max_depth=depth, verbose=False, log=None, collect=cands)
    rows = []
    for path, res in cands:
        pr = _printable_ratio(res)
        kind = ('flag' if _looks_flag(res) else
                'pem' if b'-----BEGIN' in res else
                'text' if pr >= 0.95 and len(res) >= 4 else '')
        rows.append({'depth': len(path), 'path': path, 'kind': kind, 'printable': round(pr, 3),
                     'len': len(res), 'result_hex': res[:512].hex(), 'truncated': len(res) > 512,
                     'preview': res[:72].decode('utf-8', 'replace') if pr >= 0.6 else None})
    order = {'flag': 0, 'pem': 1, 'text': 2, '': 3}
    # 同档内长度升序：真实解码通常让数据变短，rot13/rot47/xor 等噪声变换不改变长度
    rows.sort(key=lambda r: (r['depth'], order[r['kind']], -r['printable'], r['len']))
    top = max(1, int(a.top))
    shown = rows[:top]
    verdict = (f'命中 {found_path!r}' if found is not None
               else '无 flag 特征（随机 token / PEM 请按路径用 --layers 解）')
    lines = [f'[decode] 候选 {len(rows)} 条（深度 ≤{depth}），显示前 {len(shown)} 条（--top 调整，--json 给全量）；'
             f'自动判定：{verdict}']
    for r in shown:
        pv = f'  {r["preview"]!r}' if r['preview'] is not None else ''
        lines.append(f'  d{r["depth"]} {"/".join(r["path"]):<26} [{r["kind"] or "-":<4}] '
                     f'print={r["printable"]:.2f} len={r["len"]:<5}{pv}')
    C.emit({'event': 'hit' if found is not None else 'result', 'kind': 'encode',
            'found': found is not None, 'path': found_path, 'total': len(rows),
            'candidates': rows,          # JSON 给全量，便于程序筛选路径；--top 只裁剪上面的可读文本
            'text': '\n'.join(lines)})


def cmd_encode(a):
    if a.data_hex is not None:
        data = _hex_arg(a.data_hex, '--data-hex')
    else:
        data = a.data.encode('utf-8')
    depth = getattr(a, 'depth', None)
    if depth is not None and not 1 <= depth <= 6:
        _err(f'--depth 须在 1~6，收到 {depth}')
    if getattr(a, 'layers', None):
        return _encode_layers(a, data)
    if getattr(a, 'all', False):
        return _encode_all(a, data)
    steps = []
    got, path = auto_decode(data, max_depth=depth or 4, verbose=False, log=steps.append)
    for line in steps:
        _diag(line)
    result = f'\n[decode] 路径={path}\n  结果={got!r}'
    if got is not None:
        C.emit({'event': 'hit', 'kind': 'encode', 'found': True, 'path': path,
                'result_hex': got.hex(), 'text': result})
    else:
        C.emit({'event': 'result', 'kind': 'encode', 'found': False, 'path': path,
                'result_hex': None, 'text': result})


def main(argv=None):
    a = build_parser().parse_args(argv)
    C.apply_output_args(a)
    G.init_backend(a.backend)
    handler = {'selftest': cmd_selftest, 'tea': cmd_tea, 'speck': cmd_speck, 'rc4': cmd_rc4,
               'lcg': cmd_lcg, 'md5': cmd_md5, 'rsa': cmd_rsa, 'encode': cmd_encode,
               'mdext': cmd_mdext, 'bm': cmd_bm, 'zipbrute': cmd_zipbrute,
               'eccscan': cmd_eccscan}[a.cmd]
    rc = handler(a)
    # 只有 selftest 的 int 返回值表示失败项数，才映射为退出码；其余命令的返回值一律忽略，
    # 成功=0（否则如 eccscan 命中返回私钥 k 时，进程退出码会变成 k）。
    sys.exit(rc if (a.cmd == 'selftest' and isinstance(rc, int)) else 0)


if __name__ == '__main__':
    main()
