## Installation & Setup

### Prerequisites

- Python 3.7+
- NumPy
- PIL/Pillow

### Installation

```bash
pip install numpy pillow
```

### Project Structure

```
ACMSE_2026/
├── src/
│   └── fast_segment.py    # Core segmentation algorithm
├── solve.py               # Main processing script
├── evaluate_train.py      # Training evaluation
├── generate_outputs.py    # Output generation
├── verify_masks.py        # Mask verification
├── train/                 # Training data
├── test/                  # Test data
└── outputs/               # Generated segmentation results
```

---

## Usage

### Basic Usage

```bash
# Process all images in test/images and save to outputs/
python solve.py

# Custom input/output directories
python solve.py --input test/images --output outputs

# Process with verification against training masks
python solve.py --verify
```

## License

This project is submitted for the ACMSE 2026 contest. All code is original and follows contest guidelines.
