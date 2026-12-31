"""Check tracked paths, including published history, before repository publication."""
import argparse
from pathlib import PurePosixPath
import subprocess
import sys

ALLOWED_ROOTS = {'.github', 'socrates', 'tests', 'web', 'scripts'}
ALLOWED_FILES = {'.gitignore', 'pyproject.toml', 'README.md', 'LICENSE', 'CONTRIBUTING.md', 'SECURITY.md'}
FORBIDDEN_PARTS = {'.sync-backup', '.venv', 'node_modules', '__pycache__', '.pytest_cache',
                   'data', 'output', 'runtime', 'checkpoints', 'artifacts', 'dist', 'build'}
FORBIDDEN_SUFFIXES = {'.tex', '.bib', '.pdf', '.zip', '.sqlite', '.sqlite3', '.db', '.cbm',
                      '.safetensors', '.pt', '.pth', '.bin', '.jsonl', '.csv',
                      '.png', '.jpg', '.jpeg', '.webp'}


def violation(path):
    value = PurePosixPath(path)
    parts = value.parts[2:] if value.parts[:2] == ('socrates', 'runtime') else value.parts
    if any(part in FORBIDDEN_PARTS for part in parts):
        return True
    if value.suffix.lower() in FORBIDDEN_SUFFIXES or value.name in {'.env', '.DS_Store'}:
        return True
    return value.parts[0] not in ALLOWED_ROOTS and path not in ALLOWED_FILES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', action='store_true', help='Also check all paths reachable from HEAD')
    args = parser.parse_args()
    paths = set(subprocess.check_output(['git', 'ls-files', '-z']).decode().split('\0')) - {''}
    if args.history:
        output = subprocess.check_output(['git', 'rev-list', '--objects', 'HEAD']).decode()
        paths.update(row.split(' ', 1)[1] for row in output.splitlines() if ' ' in row)
    paths.discard('')
    bad = sorted(path for path in paths if violation(path))
    if bad:
        print('Publication boundary violations:\n' + '\n'.join(bad), file=sys.stderr)
        return 1
    print(f'Publication boundary passed ({len(paths)} tracked/history paths).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
