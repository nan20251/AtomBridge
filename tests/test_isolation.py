"""独立性自检：确认本项目的代码不依赖任何其他项目。

检查三件事：
  1. `atombridge` 及其全部子模块的实际文件都落在项目目录内；
  2. 源码里没有指向其他项目或本集群的硬编码引用；
  3. 从任意工作目录都能导入（不依赖 cwd）。

用法:
  python tests/test_isolation.py
"""
import importlib
import pkgutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN = ('SiteMDN', 'sitemdn', 'tscore', 'Tscore', 'DeepPpIScore', 'EBMDock',
             '/XYFS03', '/HOME', 'workspace/')


def check_modules_live_inside():
    sys.path.insert(0, str(PROJECT_ROOT))
    import atombridge
    modules = [atombridge] + [importlib.import_module(m.name)
                              for m in pkgutil.walk_packages(atombridge.__path__, 'atombridge.')]
    outside = []
    for m in modules:
        f = getattr(m, '__file__', None)
        if f and not Path(f).resolve().is_relative_to(PROJECT_ROOT):
            outside.append((m.__name__, f))
    assert not outside, f'以下模块不在项目目录内: {outside}'
    print(f'ok  {len(modules)} 个模块全部位于项目目录内')


def check_no_foreign_references():
    hits = []
    me = Path(__file__).resolve()
    for path in sorted(PROJECT_ROOT.rglob('*.py')):
        if '__pycache__' in path.parts or path.resolve() == me:
            continue
        for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            for token in FORBIDDEN:
                if token in line:
                    hits.append(f'{path.relative_to(PROJECT_ROOT)}:{lineno}: {token} -> {line.strip()[:70]}')
    assert not hits, '源码里存在外部项目引用:\n  ' + '\n  '.join(hits)
    print('ok  源码无外部项目引用')


def check_import_from_elsewhere():
    import subprocess
    cwd = '/tmp'
    code = ('import sys; sys.path.insert(0, %r); '
            'import atombridge, atombridge.model, atombridge.training, atombridge.equivariant; '
            'print("ok")' % str(PROJECT_ROOT))
    r = subprocess.run([sys.executable, '-c', code], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, f'从 {cwd} 导入失败:\n{r.stderr[-800:]}'
    print(f'ok  可从 {cwd} 导入')


if __name__ == '__main__':
    check_modules_live_inside()
    check_no_foreign_references()
    check_import_from_elsewhere()
    print('isolation checks passed')
