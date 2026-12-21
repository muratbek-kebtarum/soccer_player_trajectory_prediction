import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path

    import marimo as mo

    from public_metrics import load_public_metrics

    data = load_public_metrics(Path(__file__).with_name("results.json"))
    return data, mo


@app.cell
def _(data, mo):
    pilot = data["pilot"]
    mo.md(f"""
    # Soccer player trajectory prediction

    The model forecasts one player's position two seconds ahead. The experiment
    compares calibrated regions by **coverage** and **area**.

    ## GPU pilot

    | Metric | Value |
    |:--|--:|
    | Validation position error at 2 s | {pilot["validation_error_2s_m"]:.2f} m |
    | Validation Gaussian NLL | {pilot["validation_nll"]:.2f} |
    | Epoch time | {pilot["seconds"]:.2f} s |
    | Peak PyTorch allocation | {pilot["peak_cuda_mib"]:.1f} MiB |

    The pilot checks the training pipeline on a subset. Its validation metrics
    are separate from the held-out results.
    """)
    return


@app.cell
def _(data, mo):
    lines = ["## Held-out results at two seconds", ""]
    if data["full_runs"]:
        lines += [
            "| Method | Joint coverage | Mean area | Mean error |",
            "|:--|--:|--:|--:|",
        ]
        for row in data["full_runs"]:
            method = row["method"].replace("_", " ")
            coverage = row["joint_coverage"]
            area = row["mean_area_m2"]
            error = row["mean_error_m"]
            lines.append(f"| {method} | {coverage:.1%} | {area:.1f} m² | {error:.2f} m |")
        lines += ["", "The nominal coverage target is 95%."]
    else:
        lines.append("Full-run results have yet to be published.")
    mo.md("\n".join(lines))
    return


if __name__ == "__main__":
    app.run()
