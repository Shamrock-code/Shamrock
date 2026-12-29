# History graphs

CI metrics are stored on the
[`metrics-history`](https://github.com/Shamrock-code/Shamrock/tree/metrics-history)
branch. The charts below load those live series.

## Doxygen warnings

CI records the number of Doxygen warnings produced when the documentation is
built.

```{raw} html
<iframe
  src="../_static/doxygen_warnings.html"
  title="Doxygen warning count over time"
  width="100%"
  height="600"
  style="border: none;"
></iframe>
```

Raw JSON:
[doxygen_warnings.json](https://raw.githubusercontent.com/Shamrock-code/Shamrock/refs/heads/metrics-history/output/doxygen_warnings.json).

## Compile peak RSS (top 10 files)

CI records per-translation-unit compiler peak RSS. The chart keeps only the
top 10 files of each commit: a file that drops out of that ranking is omitted
at that date (`null` y, `connectgaps: false`).

```{raw} html
<iframe
  src="../_static/compile_memory_top10.html"
  title="Top 10 compile peak RSS over time"
  width="100%"
  height="700"
  style="border: none;"
></iframe>
```

Raw Plotly JSON:
[compile_memory_top10.json](https://raw.githubusercontent.com/Shamrock-code/Shamrock/refs/heads/metrics-history/output/compile_memory_top10.json).

The org website (`https://shamrock-code.github.io/`) is same-origin with the
published Sphinx docs, so it can embed this chart with:

```html
<iframe
  src="https://shamrock-code.github.io/Shamrock/sphinx/_static/doxygen_warnings.html"
  title="Doxygen warning count over time"
  width="100%"
  height="600"
  style="border: none;"
></iframe>
```

## Correction for runner speed

GitHub runners do not all have the same CPU, and the same build can take more
than twice as long on one runner as on another. The build, parse, codegen and
function-set charts below are therefore corrected for the speed of the runner,
so they show times on a typical runner rather than the measured ones.

The speed is measured from each report itself: the average time to instantiate
`nlohmann::basic_json<>::parse`, which is vendored code that Shamrock changes do
not affect. Parse times are divided by the slowdown relative to a reference
runner, and codegen times by that slowdown to the power 0.73, because codegen
varies less between runners (fitted on the August to December 2026 history).
Builds whose report lacks this template are omitted from these charts.

The constants are in
[`tools/make_metrics_datasets.py`](https://github.com/Shamrock-code/Shamrock/blob/main/tools/make_metrics_datasets.py).
Updating nlohmann_json or the compiler of the build-profile job changes the
benchmark itself, so recalibrate `RUNNER_BENCHMARK_REF_MS` when that happens.
The datasets are rebuilt from the raw reports on each push to `main`, so a new
calibration applies to the whole history.

## Build time

CI records ClangBuildAnalyzer compile times: the sum of frontend parsing and
backend codegen across translation units. That is cumulative compiler work, not
wall-clock time. Lines are corrected for runner speed, and the faded points are
the totals as recorded. The right axis shows how many translation units were profiled.
See [Profiling build performance / time](build-profiling.md).

```{raw} html
<iframe
  src="../_static/build_time_total.html"
  title="Build time and translation units over time"
  width="100%"
  height="640"
  style="border: none;"
></iframe>
```

Raw JSON:
[build_time_total.json](https://raw.githubusercontent.com/Shamrock-code/Shamrock/refs/heads/metrics-history/output/build_time_total.json).

The org website can embed this chart with:

```html
<iframe
  src="https://shamrock-code.github.io/Shamrock/sphinx/_static/build_time_total.html"
  title="Build time and translation units over time"
  width="100%"
  height="640"
  style="border: none;"
></iframe>
```

## Parse time (top 10 files)

CI records ClangBuildAnalyzer frontend parse times per translation unit. The
chart keeps only the top 10 files of each commit: a file that drops out of that
ranking is omitted at that date (`null` y, `connectgaps: false`). Object-file
paths are mapped back to source paths. See
[Profiling build performance / time](build-profiling.md).

```{raw} html
<iframe
  src="../_static/parse_time_top10.html"
  title="Top 10 files that took longest to parse"
  width="100%"
  height="700"
  style="border: none;"
></iframe>
```

Raw Plotly JSON:
[parse_time_top10.json](https://raw.githubusercontent.com/Shamrock-code/Shamrock/refs/heads/metrics-history/output/parse_time_top10.json).

The org website can embed this chart with:

```html
<iframe
  src="https://shamrock-code.github.io/Shamrock/sphinx/_static/parse_time_top10.html"
  title="Top 10 files that took longest to parse"
  width="100%"
  height="700"
  style="border: none;"
></iframe>
```

## Codegen time (top 10 files)

CI records ClangBuildAnalyzer backend codegen time per translation unit. The
chart keeps only the top 10 files of each commit: a file that drops out of
that ranking is omitted at that date (`null` y, `connectgaps: false`).
Object-file paths are mapped back to source paths. See
[Profiling build performance / time](build-profiling.md).

```{raw} html
<iframe
  src="../_static/codegen_time_top10.html"
  title="Top 10 codegen time over time"
  width="100%"
  height="700"
  style="border: none;"
></iframe>
```

Raw Plotly JSON:
[codegen_time_top10.json](https://raw.githubusercontent.com/Shamrock-code/Shamrock/refs/heads/metrics-history/output/codegen_time_top10.json).

The org website can embed this chart with:

```html
<iframe
  src="https://shamrock-code.github.io/Shamrock/sphinx/_static/codegen_time_top10.html"
  title="Top 10 codegen time over time"
  width="100%"
  height="700"
  style="border: none;"
></iframe>
```

## Function sets (top 10 compile / optimize)

CI records ClangBuildAnalyzer function-set compile/optimize times. The chart
keeps only the top 10 function sets of each commit: a set that drops out of
that ranking is omitted at that date (`null` y, `connectgaps: false`).
See [Profiling build performance / time](build-profiling.md).

```{raw} html
<iframe
  src="../_static/function_sets_top10.html"
  title="Top 10 function sets compile / optimize time over time"
  width="100%"
  height="700"
  style="border: none;"
></iframe>
```

Raw Plotly JSON:
[function_sets_top10.json](https://raw.githubusercontent.com/Shamrock-code/Shamrock/refs/heads/metrics-history/output/function_sets_top10.json).

The org website can embed this chart with:

```html
<iframe
  src="https://shamrock-code.github.io/Shamrock/sphinx/_static/function_sets_top10.html"
  title="Top 10 function sets compile / optimize time over time"
  width="100%"
  height="700"
  style="border: none;"
></iframe>
```

## Lines of code

CI counts lines in tracked source files, excluding git submodules. Exclusive
partitions (`code`, `examples`, `doc`) sum to `all`. Nested `shammodels/*`
counts are subsets of `code`, not extra buckets. File-type totals sum the
exclusive partitions only. Both y-axes use a log scale so small series stay
visible next to the totals.

```{raw} html
<iframe
  src="../_static/loc.html"
  title="Lines of code over time"
  width="100%"
  height="900"
  style="border: none;"
></iframe>
```

Raw JSON:
[loc.json](https://raw.githubusercontent.com/Shamrock-code/Shamrock/refs/heads/metrics-history/output/loc.json).

The org website can embed this chart with:

```html
<iframe
  src="https://shamrock-code.github.io/Shamrock/sphinx/_static/loc.html"
  title="Lines of code over time"
  width="100%"
  height="900"
  style="border: none;"
></iframe>
```

## Lines of code: rate of change

Net lines added per calendar month, from the same `loc.json` series. Samples
are irregular (about one per month in early history, several per day later), so
each series is linearly interpolated at month boundaries and the monthly change
is the difference between consecutive boundaries. The top panel stacks the
exclusive partitions (`code`, `examples`, `doc`), so the bars add up to the
`all` line. The bottom panel shows the nested `shammodels/*` subsets of `code`.
The last bar, drawn lighter, is the current month so far: it runs from the
start of the month to the latest sample.

```{raw} html
<iframe
  src="../_static/loc_rate.html"
  title="Lines of code net change per month"
  width="100%"
  height="900"
  style="border: none;"
></iframe>
```

The org website can embed this chart with:

```html
<iframe
  src="https://shamrock-code.github.io/Shamrock/sphinx/_static/loc_rate.html"
  title="Lines of code net change per month"
  width="100%"
  height="900"
  style="border: none;"
></iframe>
```
