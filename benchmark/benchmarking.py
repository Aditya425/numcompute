import os

import matplotlib.pyplot as plt
import pandas as pd
from microbench import MBFunctionCall, MBHostInfo, MicroBench
from typing import cast


SIZES_DEFAULT = [10, 100, 1_000, 10_000, 100_000]
SIZES_SMALL = [10, 50, 100, 500, 1_000, 5_000, 10_000]


class MyBench(MicroBench, MBFunctionCall, MBHostInfo):
    outfile = "benchmark_results.jsonl"
    capture_versions = (__import__("numpy"),)


def make_bench(
    experiment="baseline",
    iterations=5,
    outfile="benchmark_results.jsonl",
    reset_outfile=True,
) -> MyBench:
    if reset_outfile and os.path.exists(outfile):
        os.remove(outfile)
    bench_class = type("_Bench", (MyBench,), {"outfile": outfile})
    return bench_class(
        experiment=experiment,
        iterations=iterations
    )  # type: ignore[return-value]


def _normalize_call_df(df: pd.DataFrame) -> pd.DataFrame:
    call_df = pd.json_normalize(df["call"].tolist())
    df["duration"] = call_df["durations"].str[0].values
    df["size"] = call_df["kwargs.size"].values
    df["name"] = call_df["name"].values
    return df


def extract_results(bench: MyBench) -> pd.DataFrame:
    df = cast(pd.DataFrame, bench.get_results(format="df"))
    return _normalize_call_df(df)


def load_results(outfile: str) -> pd.DataFrame:
    df = pd.read_json(outfile, lines=True)
    return _normalize_call_df(df)


def print_env(df: pd.DataFrame) -> None:
    row = df.iloc[0]
    env = {
        "Hostname": row["host"]["hostname"],
        "OS": row["host"]["os"],
        "CPU cores (logical)": row["host"]["cpu_cores_logical"],
        "CPU cores (physical)": row["host"]["cpu_cores_physical"],
        "RAM (GB)": f"{row['host']['ram_total'] / 1e9:.1f}",
        "Python version": row["python"]["version"],
        "Python executable": row["python"]["executable"],
        "NumPy version": row["python"]["loaded_packages"]["numpy"],
        "microbench version": row["mb"]["version"],
        "Duration counter": row["mb"]["duration_counter"],
        "Timezone": row["mb"]["timezone"],
    }
    print(pd.DataFrame(env.items(), columns=["Property", "Value"]))


def make_pivot(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(
        index="size",
        columns="name",
        values="duration",
        aggfunc="mean",
    )


def plot_pairs(
    pivot: pd.DataFrame,
    pairs: list[tuple[str, list[str]]],
    logx: bool = True,
    logy: bool = True,
    ncols: int = 2,
) -> None:
    n = len(pairs)
    nrows = (n + ncols - 1) // ncols
    _, axes = plt.subplots(
        nrows, ncols,
        figsize=(6 * ncols, 4 * nrows),
        squeeze=False,
    )
    axes_flat = axes.flatten()

    for idx, (title, cols) in enumerate(pairs):
        ax = axes_flat[idx]
        available = [c for c in cols if c in pivot.columns]
        if available:
            pivot[available].dropna().plot(
                kind="line", marker="o", logx=logx, logy=logy, ax=ax,
            )
        ax.set_title(title)
        ax.set_xlabel("Array size")
        ax.set_ylabel("Duration (seconds)")
        ax.grid(True, which="both", ls="--", alpha=0.5)
        ax.legend()

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()
    plt.show()


def print_speedup_summary(
    pivot: pd.DataFrame,
    functions: list[tuple[str, list[str]]],
) -> None:
    summary_data = []
    for func_name, cols in functions:
        available = [c for c in cols if c in pivot.columns]
        if len(available) == 2:
            valid = pivot[available].dropna()
            if valid.empty:
                continue
            max_size = valid.index.max()
            numpy_t: float = valid.loc[
                max_size,
                available[0]]  # type: ignore[assignment]
            loop_t: float = valid.loc[
                max_size,
                available[1]]  # type: ignore[assignment]
            speedup = loop_t / numpy_t if numpy_t > 0 else float("inf")
            summary_data.append({
                "Function": func_name,
                "Max size": max_size,
                "numcompute (ms)": f"{numpy_t * 1000:.4f}",
                "Loop (ms)": f"{loop_t * 1000:.4f}",
                "Speedup": f"{speedup:.2f}x",
            })
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
