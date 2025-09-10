import warnings
from pathlib import Path
import matplotlib.pyplot as plt

# Suppress seaborn/matplotlib warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# === Output directory for PDFs ===
OUTDIR = Path("figures_pdf")
OUTDIR.mkdir(exist_ok=True)

def save_pdf(name: str, dpi: int = 300, close: bool = True) -> None:
    """
    Save the current matplotlib figure as a PDF.

    Args:
        name (str): The filename (without extension).
        dpi (int): Resolution of the PDF (default=300).
        close (bool): Whether to close the figure after saving.
    """
    path = OUTDIR / f"{name}.pdf"
    plt.savefig(path, format="pdf", dpi=dpi,
                bbox_inches="tight", pad_inches=0)
    print(f"✓ PDF saved to → {path}")
    if close:
        plt.close()
