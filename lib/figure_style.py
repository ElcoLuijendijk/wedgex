"""
Figure style for the manuscript, following the figure guidelines of Tektonika.

Tektonika uses the Open Sans font, and text in figures should be at least 6 pt at the final size. The figures of wedgex are made at the final size, with a width of 170 mm for figures that span the text width. The font size is 8 pt, so that the relative font size 'small' (6.7 pt) is still above the minimum.

Open Sans is used if matplotlib can find it, either as an installed system font or in the TeX distribution, or in a directory given by the environment variable WEDGEX_FONT_DIR. Otherwise the default font of matplotlib is used.
"""

import glob
import os

import matplotlib
from matplotlib import font_manager

# width of figures that span the text width of the manuscript (inch)
text_width = 170 / 25.4

# directories that are searched for the Open Sans font files
font_dirs = ['/usr/local/texlive/*/texmf-dist/fonts/truetype/ascender/opensans',
             '/Library/TeX/Root/texmf-dist/fonts/truetype/ascender/opensans',
             '/usr/share/texlive/texmf-dist/fonts/truetype/ascender/opensans',
             '/usr/share/fonts/truetype/open-sans',
             os.path.expanduser('~/Library/Fonts')]


def add_open_sans():
    """
    Register the Open Sans font files with matplotlib and return True if the font is available.
    """

    dirs = font_dirs + [os.environ['WEDGEX_FONT_DIR']] if 'WEDGEX_FONT_DIR' in os.environ else font_dirs
    for pattern in dirs:
        for fn in glob.glob(os.path.join(pattern, 'OpenSans-*.ttf')):
            font_manager.fontManager.addfont(fn)

    return 'Open Sans' in {f.name for f in font_manager.fontManager.ttflist}


def set_tektonika_style(font_size=8):
    """
    Set the matplotlib parameters for figures in the manuscript.

    Parameters
    ----------
    font_size : float
        Font size of labels and text (pt). The tick labels and legends use a font size that is 1 pt smaller.

    Returns
    -------
    font : string
        Name of the font that is used
    """

    font = 'Open Sans' if add_open_sans() else matplotlib.rcParams['font.sans-serif'][0]

    matplotlib.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': [font, 'DejaVu Sans'],
        'font.size': font_size,
        'axes.titlesize': font_size,
        'axes.labelsize': font_size,
        'xtick.labelsize': font_size - 1,
        'ytick.labelsize': font_size - 1,
        'legend.fontsize': font_size - 1,
        'mathtext.fontset': 'custom',
        'mathtext.rm': font,
        'mathtext.it': '%s:italic' % font,
        'mathtext.bf': '%s:bold' % font,
        'mathtext.default': 'regular',
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'lines.linewidth': 1.0,
        'pdf.fonttype': 42,
        'savefig.dpi': 300})

    return font
