# Contributing

Thank you for your interest in contributing to the SiLM Toolkit!

## How to Contribute

### Reporting Issues
- Use GitHub Issues to report bugs or request features
- Include your Python version, OS, GPU model, and CUDA version
- Provide minimal reproducible examples when possible

### Pull Requests
1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes with clear commit messages
4. Ensure all existing functionality still works
5. Submit a pull request with a description of changes

### Code Style
- Follow PEP 8 conventions
- Use descriptive variable names
- Add docstrings for all public functions and classes
- Keep comments in English

### Testing
- Test with both 3-FOV and 4-FOV configurations
- Verify GUI dialogs work correctly on your platform
- Check CUDA DLL compatibility if modifying fitting code

## Development Setup

```bash
git clone https://github.com/KanchanawongLab/silm-toolkit](https://github.com/KanchanawongLab/SiLM.git
cd silm-toolkit
pip install -r requirements.txt
```

## Project Structure

```
silm-toolkit/
├── multi_fov_align.py          # Multi-FOV alignment pipeline
├── silm_spot_detection.py      # Spot detection and ROI extraction
├── silm_pipeline.py            # SiLM processing pipeline
├── silm_viewer.py              # Interactive PyQt5 viewer
├── requirements.txt            # Python dependencies
├── README.md                   # Project overview
├── LICENSE                     # MIT License
├── CHANGELOG.md                # Version history
├── CONTRIBUTING.md             # This file
├── pipeline_workflow.md        # Detailed workflow guide
├── api_reference.md            # API documentation
├── .gitignore                  # Git ignore rules
└── GPU_fit/                    # CUDA source & build scripts
    ├── silm_gauss_fit.cu       # 2D Gaussian MLE CUDA kernel
    ├── gaussfit_Nbg.cu         # N/bg fitting CUDA kernel
    ├── silm_lse_zrange.cu      # SiLM z-fitting CUDA kernel
    ├── gmm_align.cu            # GMM point-cloud multi-FOV registration kernel
    ├── compile.bat             # Windows build script
    ├── Makefile                # Linux build script
    ├── CMakeLists.txt          # CMake cross-platform build
    ├── BUILD.md                # Detailed build instructions
    └── test_cuda_dlls.py       # DLL verification test
```
