"""
plot_style.py - colors, matplotlib settings and small drawing helpers shared by all figures,
so each quantity keeps one color everywhere.

AI use: written with help from Claude (Anthropic), Dec 2026; reviewed and tested by the group.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import config

# The five rings of beams, from ring E at 54 deg (dark teal) to ring A at 84 deg (light teal).
RING_COLORS = {"E": "#1f6f6f", "D": "#3a8686", "C": "#54a1a1", "B": "#79b5b5", "A": "#9fc8c8"}
PTV_COLOR = "#a00000"
OAR_COLOR = "#5e4c5f"                  # dull purple
HEAD_COLOR = "#b8b8b8"
# Task 1: the rods gray, the MRI slice light gold, the fiducials dull purple.
ROD_COLOR = "#999999"
SLICE_COLOR = "#ffbb6f"
FIDUCIAL_COLOR = "#5e4c5f"
# Tasks 3 and 4: the lookup table teal, the values given in the assignment red, the DAF past 170 mm gray.
TABLE_COLOR = "#298c8c"
ASSIGNMENT_POINT_COLOR = "#a00000"
EXTENSION_COLOR = "#b8b8b8"
# Task 7: beams that miss the OAR gray, beams that cross it from light to dark red by volume.
SAFE_COLOR = "#b8b8b8"
UNSAFE_LIGHT, UNSAFE_DARK = "#d8a6a6", "#a00000"
BEAM_COLOR = "#298c8c"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 8.5,
                     "legend.frameon": True, "legend.framealpha": 0.85,
                     "legend.facecolor": "white", "legend.edgecolor": "none",
                     "savefig.dpi": 160, "savefig.bbox": "tight"})


def save_figure(fig, name):
    """Save the figure as outputs/<name>.png and close it."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    path = os.path.join(config.OUTPUT_DIR, name + ".png")
    fig.savefig(path)
    plt.close(fig)
    print(f"saved {os.path.relpath(path, os.path.dirname(config.OUTPUT_DIR))}")


def equal_3d_axes(ax, points_mm):
    """Same scale on x, y and z around the given points, with axis labels in mm."""
    points_mm = np.asarray(points_mm)
    center = (points_mm.max(axis=0) + points_mm.min(axis=0)) / 2
    half = (points_mm.max(axis=0) - points_mm.min(axis=0)).max() / 2 * 1.05
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")


def draw_sphere(ax, center, radius, color, alpha=0.35):
    """A see-through sphere surface in a 3D axes."""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 30), np.linspace(0, np.pi, 16))
    ax.plot_surface(center[0] + radius * np.cos(u) * np.sin(v), center[1] + radius * np.sin(u) * np.sin(v),
                    center[2] + radius * np.cos(v), color=color, alpha=alpha, linewidth=0)


def draw_head(ax):
    """The head ellipsoid as a light wireframe."""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 25), np.linspace(0, np.pi, 13))
    a, b, c = config.HEAD_SEMI_AXES_mm
    x0, y0, z0 = config.HEAD_CENTER_mm
    ax.plot_wireframe(x0 + a * np.cos(u) * np.sin(v), y0 + b * np.sin(u) * np.sin(v), z0 + c * np.cos(v),
                      color=HEAD_COLOR, linewidth=0.4, alpha=0.6)
