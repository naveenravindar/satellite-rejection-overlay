"""Headless entry point: python -m satoverlay.cli [--png] [-o out] files..."""
import argparse
import sys

from . import pipeline


def main(argv=None):
    ap = argparse.ArgumentParser(description='Extract satellite trails from linear rejection maps.')
    ap.add_argument('files', nargs='+')
    ap.add_argument('-o', '--out')
    ap.add_argument('--png', action='store_true', help='16-bit stretched PNG instead of linear TIFF')
    ap.add_argument('--sum', action='store_true', help='combine files by sum instead of max')
    ap.add_argument('--masters', action='store_true',
                    help='inputs are integrated masters: use their embedded high-rejection map')
    a = ap.parse_args(argv)
    fmt = 'png' if a.png else 'tiff'
    out = a.out or pipeline.default_output(a.files[0], fmt)
    last = [-1]

    def prog(frac, msg):
        pct = int(frac * 100)
        if pct != last[0]:
            last[0] = pct
            print(f'{pct:3d}%  {msg}', flush=True)
    pipeline.run(a.files, out, fmt, combine='sum' if a.sum else 'max', masters=a.masters,
                 progress=prog, log=print)


if __name__ == '__main__':
    sys.exit(main())
