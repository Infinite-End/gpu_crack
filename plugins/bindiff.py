"""逐块比较两个文件并报告首个差异。"""
import argparse
import json
import sys

from _fileio import BLOCK_SIZE, open_regular

KERNEL = dict(stdlib_only=True, name='bindiff', help='二进制文件比较，报告首个不同字节的偏移')


def first_difference(left, right):
    offset = 0
    while True:
        a, b = left.read(BLOCK_SIZE), right.read(BLOCK_SIZE)
        if a != b:
            for index, (x, y) in enumerate(zip(a, b)):
                if x != y:
                    return offset + index
            return offset + min(len(a), len(b))
        if not a:
            return None
        offset += len(a)


def main(argv=None):
    parser = argparse.ArgumentParser(description=KERNEL['help'])
    parser.add_argument('left', help='第一个文件')
    parser.add_argument('right', help='第二个文件')
    parser.add_argument('--json', action='store_true', help='输出 JSON')
    args = parser.parse_args(argv)
    try:
        with open_regular(args.left) as left, open_regular(args.right) as right:
            offset = first_difference(left, right)
    except OSError as exc:
        parser.exit(2, f'bindiff: {exc}\n')
    if args.json:
        print(json.dumps(dict(equal=offset is None, first_difference=offset)))
    else:
        print('文件相同' if offset is None else f'首个差异偏移: {offset} (0x{offset:x})')
    return int(offset is not None)


if __name__ == '__main__':
    sys.exit(main())
