from unittest import mock
import warnings

import pytest
from rich.console import Console

from Spec7DT.utils.reporting import (
    RichPipelineReporter,
    emit_alert,
    emit_detail,
    pipeline_warning_context,
    reporter_context,
)


def test_reporter_tracks_overall_and_current_step_progress():
    fake_progress = mock.Mock()
    fake_progress.add_task.side_effect = [10, 20]
    with mock.patch("Spec7DT.utils.reporting.Progress", return_value=fake_progress):
        reporter = RichPipelineReporter(progress=True, verbose=False)
        reporter.start(total_steps=3)
        reporter.start_step("Background", total_targets=5)
        reporter.set_target("Background", "G1/OBS/B")
        reporter.advance_target()
        reporter.finish_step("Background")
        reporter.stop()

    assert fake_progress.add_task.call_args_list == [
        mock.call("Pipeline steps", total=3),
        mock.call("Background", total=5),
    ]
    fake_progress.update.assert_any_call(20, description="Background: G1/OBS/B")
    fake_progress.advance.assert_any_call(20, 1)
    fake_progress.advance.assert_any_call(10, 1)
    fake_progress.stop.assert_called_once_with()
    assert reporter.step_completed == 1


def test_detail_is_suppressed_by_default_and_visible_when_verbose():
    quiet_console = Console(record=True, width=100)
    quiet = RichPipelineReporter(progress=False, verbose=False, console=quiet_console)
    with reporter_context(quiet):
        emit_detail("hidden detail")
    assert "hidden detail" not in quiet_console.export_text()

    verbose_console = Console(record=True, width=100)
    verbose = RichPipelineReporter(progress=False, verbose=True, console=verbose_console)
    with reporter_context(verbose):
        emit_detail("visible detail")
    assert "visible detail" in verbose_console.export_text()


def test_direct_alert_preserves_warning_semantics():
    with pytest.warns(RuntimeWarning, match="G1/OBS/B: unusable filter"):
        emit_alert("unusable filter", context="G1/OBS/B")


def test_pipeline_alerts_display_once_and_are_grouped_in_summary():
    console = Console(record=True, width=160)
    reporter = RichPipelineReporter(progress=False, verbose=False, console=console)
    reporter.start(total_steps=1)
    with reporter_context(reporter):
        emit_alert(
            "Filter is outside the supported range.",
            context="G1/OBS/B1",
            dedupe_key="filter.range",
        )
        emit_alert(
            "Filter is outside the supported range.",
            context="G2/OBS/B2",
            dedupe_key="filter.range",
        )
    reporter.summary([])

    output = console.export_text()
    assert output.count("Warning: G1/OBS/B1") == 1
    assert "G2/OBS/B2" in output
    assert "Pipeline alerts" in output
    record = next(iter(reporter._alerts.values()))
    assert record["count"] == 2
    assert record["contexts"] == ["G1/OBS/B1", "G2/OBS/B2"]


def test_pipeline_alerts_can_be_suppressed_while_still_counted():
    console = Console(record=True, width=100)
    reporter = RichPipelineReporter(
        progress=False,
        verbose=False,
        show_alerts=False,
        console=console,
    )
    reporter.start(total_steps=1)
    with reporter_context(reporter):
        emit_alert("Hidden alert", context="G1/OBS/B", dedupe_key="hidden")
    reporter.summary([])

    assert "Hidden alert" not in console.export_text()
    assert reporter._alerts[("warning", "hidden")]["count"] == 1


def test_pipeline_alerts_can_be_deferred_to_summary():
    console = Console(record=True, width=120)
    reporter = RichPipelineReporter(
        progress=False,
        show_alerts=True,
        live_alerts=False,
        console=console,
    )
    reporter.start(total_steps=1)
    with reporter_context(reporter):
        emit_alert("Deferred alert", context="NGC1/OBS/B", dedupe_key="deferred")

    assert "Deferred alert" not in console.export_text()
    reporter.summary([])
    output = console.export_text()
    assert "Pipeline alerts" in output
    assert "Deferred alert" in output


def test_python_warnings_are_grouped_by_pipeline_reporter():
    console = Console(record=True, width=160)
    reporter = RichPipelineReporter(
        progress=False,
        show_alerts=True,
        live_alerts=False,
        console=console,
    )
    reporter.start(total_steps=1)
    with reporter_context(reporter), pipeline_warning_context(reporter):
        warnings.warn(
            "Empirical PSF construction failed for NGC1/OBS/B1: fitting failed",
            RuntimeWarning,
        )
        warnings.warn(
            "Empirical PSF construction failed for NGC2/OBS/B2: fitting failed",
            RuntimeWarning,
        )

    assert "Empirical PSF" not in console.export_text()
    reporter.summary([])
    output = console.export_text()
    assert "Empirical PSF construction failed for {target}: fitting failed" in output
    record = next(iter(reporter._alerts.values()))
    assert record["count"] == 2
    assert record["contexts"] == ["NGC1/OBS/B1", "NGC2/OBS/B2"]
