# PyInstaller build specification for DSP Image Enhancement Workbench.
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

ROOT = Path(SPECPATH)

analysis = Analysis(
    [str(ROOT / "image_processing_app.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=collect_data_files("matplotlib"),
    hiddenimports=[
        "scipy.signal",
        "matplotlib.backends.backend_qtagg",
        "PyQt6.QtMultimedia",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="DSPImageWorkbench",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon=str(ROOT / "dsp_icon.ico"),
)
