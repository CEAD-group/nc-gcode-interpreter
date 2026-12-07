"""NcError exposes an error's source location as data (line / column / context
/ line_text) instead of only as a formatted string, while remaining a
ValueError subclass so existing `except ValueError` handlers keep working."""

import pytest
from nc_gcode_interpreter import NcError, nc_to_dataframe


def test_nc_error_is_a_value_error_subclass():
    assert issubclass(NcError, ValueError)
    with pytest.raises(ValueError):
        nc_to_dataframe("X=R99\n")  # undefined variable


def test_syntax_error_carries_line_and_column():
    # The malformed token is on line 2; the parser reports its column.
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G1 X10\nX20 Y((\nX30\n")
    e = exc.value
    assert e.line == 2
    assert isinstance(e.column, int) and e.column > 0
    assert e.line_text == "X20 Y(("
    assert e.context == "line parsing"


def test_semantic_error_carries_line_but_no_column():
    # An undefined-variable error is anchored to a line, not a column.
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("X=R99\n")
    e = exc.value
    assert e.line == 1
    assert e.column is None
    assert e.line_text == "X=R99"


def test_location_attributes_always_present():
    # Every NcError has the four attributes, even when a value is None, so
    # callers can read them unconditionally.
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G999 X1\n")  # unknown G code
    e = exc.value
    assert e.line == 1
    for attr in ("line", "column", "context", "line_text"):
        assert hasattr(e, attr)


def test_str_is_still_the_full_message():
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("X=R99\n")
    assert "Undefined variable" in str(exc.value)


def test_kind_is_a_stable_machine_readable_discriminator():
    # #56: consumers branch on `kind` instead of string-matching the message.
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("X=R99\n")
    assert exc.value.kind == "undefined_variable"

    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G999 X1\n")
    assert exc.value.kind == "unknown_g_command"

    # Present (and stable) on every NcError, alongside the location attrs.
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G1 X10\nX20 Y((\n")
    assert exc.value.kind == "parse_context"


def test_validation_error_carries_kind_and_location():
    # #56: an undeclared axis is a validation error; it now reports both a
    # stable kind AND the source location (previously all-None).
    with pytest.raises(NcError) as exc:
        # Q is not a declared axis; the frame instruction is on line 2.
        nc_to_dataframe("G1 X0 Y0 F100\nTRANS Q=10\n")
    e = exc.value
    assert e.kind == "unexpected_axis"
    assert e.line == 2
    assert e.column is None
    assert e.line_text is not None and "Q=10" in e.line_text
    assert "Unexpected axis" in str(e)


def test_axis_used_as_variable_carries_location():
    # Declaring a variable with an axis name is a validation error that now
    # anchors to the offending DEF line.
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("DEF REAL X\n")
    e = exc.value
    assert e.kind == "axis_used_as_variable"
    assert e.line == 1
    assert e.line_text is not None and "X" in e.line_text


def test_glued_statements_report_the_second_statement_position():
    # Two DEFs with no separator on one line (#58) is malformed source. The
    # error names the trailing text and points at the column where the second
    # statement starts, on both the line and the whole-file parse paths.
    line = "DEF REAL POSE[6] = SET(0,-20,-110,0,0,0)DEF INT COUNT = 8"
    for program, context in [
        (f"G1 X1\n{line}\nG1 X2\n", "line parsing"),
        (f"G1 X1\n{line}\nIF COUNT == 8\nG1 X2\nENDIF\n", "initial file parsing"),
    ]:
        with pytest.raises(NcError) as exc:
            nc_to_dataframe(program)
        e = exc.value
        assert (e.line, e.column) == (2, 41)
        assert e.line_text == line
        assert e.context == context
        assert "unexpected text 'DEF INT COUNT = 8'" in str(e)
        assert "own line" in str(e)


def test_axis_errors_name_the_axis():
    # #143: the axis is an attribute, so a caller need not parse the message.
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G1 X0 F100\nFL[E]=10\n", extra_axes=["E"])
    assert (exc.value.kind, exc.value.axis, exc.value.line) == ("missing_axis_mapping", "E", 2)

    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G1 X0 F100\nFL[E]=10\n", extra_axes=["E"], axis_index_map={"X": 0})
    assert (exc.value.kind, exc.value.axis) == ("missing_axis_mapping", "E")

    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G1 X0 Y0 F100\nTRANS Q=10\n")
    assert (exc.value.kind, exc.value.axis) == ("unexpected_axis", "Q")

    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G1 X0 Y0 F100\nFGROUP(X, Q)\n")
    assert (exc.value.kind, exc.value.axis) == ("unexpected_axis", "Q")


def test_axis_is_none_for_other_kinds():
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("X=R99\n")
    assert exc.value.axis is None
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G1 X10\nX20 Y((\n")
    assert exc.value.axis is None


def test_axis_error_in_a_definition_file_names_the_axis():
    with pytest.raises(NcError) as exc:
        nc_to_dataframe("G1 X0 F100\n", definitions=["DEF REAL FL[3]\nFL[E]=1\n"], extra_axes=["E"])
    assert (exc.value.kind, exc.value.axis, exc.value.definition_file) == ("missing_axis_mapping", "E", 0)
