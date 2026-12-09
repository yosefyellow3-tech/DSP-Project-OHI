# DSP Image Enhancement Workbench

A standalone PyQt6 desktop application for interactively experimenting with image enhancement, spatial filters, edge detection, geometric transforms, FFT filters, synthetic noise, speech filtering, and batch export. It accepts multiple PNG, JPG, BMP, and TIFF files plus 16-bit PCM WAV audio. 

Every file can be opened in notepad to check the safety of the code for potential virus threats.

## Install

Python 3.10+ is recommended. Open Windows PowerShell in the folder with the files and run the following:

```bash
python -m venv .venv
pip install -r requirements.txt
.venv\\Scripts\\Activate.ps1
python image_processing_app.py
```

## Alternatively run:
```bash
run_signal_processing_app.bat
```

## Workflow

1. Select **Image Processing** or **Speech Processing**.

1. Select **Import Images…** and choose one or more files.

1. Select an image in the left sidebar.

1. Adjust controls in the image tabs or open **Speech Processing** to import and process a WAV file. The processed preview is rebuilt from the original media on every change.

1. Use **Save Current…** for the active image or **Process & Export All…** to save every loaded image to a selected folder.

1. Use **Reset Current** to remove the current pipeline's result.


## Implemented techniques

- Negative, piecewise contrast stretching, intensity clipping, logarithmic compression, and histogram equalization.

- Arithmetic mean, Gaussian blur, geometric, harmonic, contraharmonic, median, max, min, midpoint, and alpha-trimmed mean filters.

- 4/8-neighbor Laplacian sharpening, unsharp masking, and high-boost filtering.

- Sobel and Canny edge detection, plus rotation and scaling with reflected borders.

- Ideal, Butterworth, and Gaussian low/high-pass FFT filters, frequency Laplacian, and Butterworth band-reject filtering.

- Gaussian, salt-and-pepper, uniform, exponential, and sinusoidal periodic noise generators.

- Original/processed viewers, FFT magnitude preview, input validation, division-by-zero protection, and batch export.

- WAV speech import and original/processed playback, time waveform, FFT spectrum, spectrogram, low-pass/high-pass filters, echo, Volume boosting, and Wiener-style basic noise reduction.

- Context-sensitive controls that hide irrelevant parameters, plus a speech-duration selector that limits processing and visualization to the selected initial portion of the WAV file.

## Notes

The FFT preview is shown when a frequency-domain image filter is active. Color images are processed with channel-safe spatial/intensity operations; FFT filtering is performed on luminance and returned as a compatible grayscale result for clarity. Speech processing currently supports 16-bit PCM WAV files and converts multi-channel WAV input to mono for analysis and playback. The source is intentionally a single Python module so it is easy to study or extend for a DSP lab.


## Build a Windows EXE

The project includes `dsp_icon.ico`, `DSPImageWorkbench.spec`, and `build_windows.bat`. Run the batch file to build the EXE.

The script installs PyInstaller and the application dependencies, then creates:

```text
dist\DSPImageWorkbench.exe
```

The executable is windowed (no console window) and uses the included DSP waveform/spectrum icon. A native Windows EXE must be built on Windows because PyInstaller bundles platform-specific bootloaders.

For stronger checks, also run the application with a representative image set:

1. Load a small grayscale PNG, a color JPG, a transparent PNG, a TIFF, and a very large image.

1. Select every control in every tab and move each slider to its minimum, midpoint, and maximum.

1. Confirm that the preview never goes blank, crashes, or displays `Processing error`.

1. Test zero-valued and all-white images with the geometric, harmonic, and contraharmonic filters.

1. Test salt-and-pepper noise followed by min, max, and median filters.

1. Test every frequency filter and confirm that the FFT spectrum appears.

1. Save the current image as PNG, JPEG, and TIFF; reopen each output and compare dimensions and visual results.

1. Load at least three images, run batch export, cancel halfway through, and confirm that completed outputs are valid and original files were not changed.

1. Remove images one by one, including the active image and the last image, and confirm that the application remains usable.

Useful acceptance criteria are: no unhandled traceback; every output is `uint8`, finite, and within 0–255; dimensions are preserved; reset exactly restores the original pixels; and batch output filenames are unique. If a test fails, record the input file type, image dimensions, selected tab/control values, and exact error text.
