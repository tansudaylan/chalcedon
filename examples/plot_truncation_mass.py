#!/usr/bin/env python3
"""Plot the analytic truncated-lens mass kernel."""

from tdpy.verbosity import print

import argparse
from tdpy.cli import add_plot_arguments
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chalcedon import retr_mcutfrommscl
from chalcedon.paths import prefix_visual_filename
from tdpy.paths import utc_second_timestamp
from tdpy.plotting import plot_background_colors, save_plot, themed_plot


def visual_output_path(output_path, typeplotback=None):
    output_path = prefix_visual_filename(Path(output_path))
    if plot_background_colors(typeplotback)[0] == 'black' and 'darktheme' not in output_path.stem.split('_'):
        output_path = output_path.with_name(output_path.stem + '_darktheme' + output_path.suffix)
    return output_path


@themed_plot
def run_example(output_path):
    """Generate the dimensionless truncation-mass figure."""

    output_path = visual_output_path(output_path)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    radius_ratio = np.logspace(-2.0, 2.0, 500)
    mass_ratio = retr_mcutfrommscl(radius_ratio)

    figure, axis = plt.subplots(figsize=(6.5, 4.0), facecolor="white")
    axis.plot(radius_ratio, mass_ratio, color="#007A6F", linewidth=2.0)
    axis.scatter([1.0], [retr_mcutfrommscl(1.0)], color="#A51417", s=35, zorder=3)
    axis.annotate(
        r"$a_{cut}=a_s$",
        xy=(1.0, retr_mcutfrommscl(1.0)),
        xytext=(1.6, 0.18),
        arrowprops={"arrowstyle": "->", "color": plot_background_colors()[1]},
    )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(r"Cutoff-to-scale-radius ratio $a_{cut}/a_s$")
    axis.set_ylabel(r"Truncation-mass ratio $M_{cut}/M_s$")
    axis.grid(False)
    figure.tight_layout()

    print(f"Writing to {output_path}...")
    save_plot(figure, output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return radius_ratio, mass_ratio


@themed_plot
def run_bokeh_example(output_path):
    """Write an interactive version of the truncation-mass curve."""

    output_path = visual_output_path(output_path)
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)

    from bokeh.models import HoverTool
    from bokeh.plotting import figure

    from tdpy.plotting import save_bokeh_html

    radius_ratio = np.logspace(-2.0, 2.0, 500)
    mass_ratio = retr_mcutfrommscl(radius_ratio)
    plot = figure(
        title="Truncated-halo mass",
        x_axis_type="log",
        y_axis_type="log",
        x_axis_label="Cutoff-to-scale-radius ratio",
        y_axis_label="Truncation-mass ratio",
        width=700,
        height=440,
        sizing_mode="stretch_width",
        tools="pan,wheel_zoom,box_zoom,reset,save",
    )
    plot.line(radius_ratio, mass_ratio, line_width=2.2, color="#007A6F")
    plot.scatter(
        [1.0],
        [retr_mcutfrommscl(1.0)],
        size=10,
        color="#A51417",
        legend_label="Equal cutoff and scale radii",
    )
    plot.add_tools(
        HoverTool(tooltips=[("Radius ratio", "$x"), ("Mass ratio", "$y")])
    )
    plot.grid.visible = False
    plot.legend.location = "top_left"
    return save_bokeh_html(plot, output_path, title="Truncated-halo mass")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plot_arguments(parser)
    parser.add_argument('--typevisuback', '--typeplotback', dest='typevisuback',
                        choices=('white', 'dark'), default='white')
    parser.add_argument(
        "--bokeh",
        action="store_true",
        help="also write an interactive HTML version",
    )
    arguments = parser.parse_args()
    visuals_directory = Path(__file__).parent / "visuals"
    visuals_directory.mkdir(parents=True, exist_ok=True)
    timestamp = utc_second_timestamp()
    output_path = visual_output_path(
        visuals_directory / f"truncation_mass_{timestamp}.{arguments.typefileplot}", arguments.typevisuback
    )
    html_path = visual_output_path(visuals_directory / f"truncation_mass_{timestamp}.html", arguments.typevisuback)
    for destination in (output_path, html_path) if arguments.bokeh else (output_path,):
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
    run_example(output_path, typevisuback=arguments.typevisuback)
    if arguments.bokeh:
        run_bokeh_example(html_path, typevisuback=arguments.typevisuback)


if __name__ == "__main__":
    main()