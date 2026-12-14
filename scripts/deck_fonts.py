"""Fonts for the pictures that were shown on the slides of a talk (December 2026): text in TeX
Gyre Heros, mathematics in Computer Modern, axis labels and titles 9 pt and ticks 8 pt as seen
on the slide.

A picture of width W cm set at S pt on its slide is scaled by S / (W cm in pt), so the sizes given
to matplotlib are the seen sizes divided by that factor. The set widths were read from the PDF of
that slide deck (the image placement on each page); the deck itself is not part of this
repository. They matter only for the lettering: the data of the pictures do not depend on them.
"""

CM_PT = 72.0 / 2.54

# width each picture is set at on its slide, in pt (deck PDF, pages 8, 9, 10, 101 and 100)
SET_WIDTH_PT = {
    "u1d_gaussian_with_noise": 306.16,
    "u1d_gaussian_eps_series": 293.91,
    "u1d_book_eps_series": 293.91,
    "u2d_gaussian": 306.16,
    "u1d_gaussian_profile_still": 306.14,     # page 100; the movie's frames are the same picture
}
LABEL_PT, TICK_PT = 9.0, 8.0


def deck_sizes(name, fig_width_cm):
    """(label size, tick size) in matplotlib points for the picture `name`."""
    scale = SET_WIDTH_PT[name] / (fig_width_cm * CM_PT)
    return LABEL_PT / scale, TICK_PT / scale


def deck_rc(name, fig_width_cm):
    """rcParams for the picture `name` (use with matplotlib.rc_context)."""
    lab, tick = deck_sizes(name, fig_width_cm)
    return {"font.family": "TeX Gyre Heros", "mathtext.fontset": "cm",
            "font.size": lab, "axes.labelsize": lab, "axes.titlesize": lab,
            "xtick.labelsize": tick, "ytick.labelsize": tick, "legend.fontsize": tick}


def math_ticks(*axes):
    """Tick numbers as mathematics (Computer Modern numerals and minus sign, as in the slides)."""
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"${v:g}$")
    for ax in axes:
        ax.xaxis.set_major_formatter(f)
        ax.yaxis.set_major_formatter(f)
