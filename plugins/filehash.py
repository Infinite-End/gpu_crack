"""流式计算或验证单个文件的摘要。"""
import argparse
import hashlib
import json
import re
import sys

from _fileio import BLOCK_SIZE, open_regular

KERNEL = dict(stdlib_only=True, name='filehash', help='计算文件摘要，或与已知摘要比对')


def main(argv=None):
    parser = argparse.ArgumentParser(description=KERNEL['help'])
    parser.add_argument('file', help='待校验文件')
    parser.add_argument('--algo', choices=('sha256', 'sha512', 'sha3_256'), default='sha256')
    parser.add_argument('--expect', help='预期的十六进制摘要，大小写均可')
    parser.add_argument('--json', action='store_true', help='输出 JSON')
    args = parser.parse_args(argv)
    digest = hashlib.new(args.algo)
    if args.expect is not None and (len(args.expect) != digest.digest_size * 2
                                    or not re.fullmatch('[0-9A-Fa-f]+', args.expect)):
        parser.error(f'--expect 需要 {digest.digest_size * 2} 个十六进制字符')
    size = 0
    try:
        with open_regular(args.file) as stream:
            while block := stream.read(BLOCK_SIZE):
                digest.update(block)
                size += len(block)
    except OSError as exc:
        parser.exit(2, f'filehash: {exc}\n')
    value = digest.hexdigest()
    match = args.expect.lower() == value if args.expect is not None else None
    if args.json:
        print(json.dumps(dict(algorithm=args.algo, digest=value, bytes=size, match=match)))
    else:
        print(f'{value}  {args.file}')
        if match is not None:
            print('校验通过' if match else '摘要不匹配')
    return int(match is False)


if __name__ == '__main__':
    sys.exit(main())
