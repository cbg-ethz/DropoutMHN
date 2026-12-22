"""Synchronize parameter and hypercube panels in parameter similarity order."""

from .combined_animation import _animate_combined
from .hypercube_animation import _flow_cli

__all__ = ["animate_combined_by_parameters"]


def animate_combined_by_parameters(
    posterior,
    states,
    filename,
    *,
    fps=30,
    duration=10.0,
    random_state=0,
    layout_seed=1729,
    parameter_dpi=120,
    hypercube_dpi=96,
    overwrite=False,
    gap_pixels=18,
    vertex_scale=12.0,
    edge_scale=0.12,
    dot_size=6.0,
    label_size=9.0,
    vertical_weights=None,
    event_colors=None,
    figsize=None,
    show_progress=False,
    matrix_scale=0.35,
):
    """Render the combined panels using a tour of full log-parameter vectors.

    Selection and layout match animate_combined. The approximate closed tour
    uses unscaled Euclidean distance, including each draw's log_delta0.
    """
    return _animate_combined(
        posterior,
        states,
        filename,
        by_parameters=True,
        fps=fps,
        duration=duration,
        random_state=random_state,
        layout_seed=layout_seed,
        parameter_dpi=parameter_dpi,
        hypercube_dpi=hypercube_dpi,
        overwrite=overwrite,
        gap_pixels=gap_pixels,
        vertex_scale=vertex_scale,
        edge_scale=edge_scale,
        dot_size=dot_size,
        label_size=label_size,
        vertical_weights=vertical_weights,
        event_colors=event_colors,
        figsize=figsize,
        show_progress=show_progress,
        matrix_scale=matrix_scale,
    )


def main(argv=None):
    return _flow_cli(
        argv,
        animate_combined_by_parameters,
        "Animate matrices and hypercube flows in parameter order.",
        combined=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
