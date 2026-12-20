"""Configured axis names are not case-sensitive, as axis names in a program are (#170)."""

import pytest
from nc_gcode_interpreter import NcError, nc_to_batches, nc_to_dataframe, nc_to_rows

DEFAULT_AXES = "N, X, Y, Z, A, B, C, D, E, F, S, U, V, RA1, RA2, RA3, RA4, RA5, RA6"


def test_a_lower_case_extra_axis_is_the_axis_in_every_role():
    program = "G1 elx=5 F100\nTRANS ELX=2\nElx=1\nFL[elx]=10\nR1=FL[3]\n"
    df, state = nc_to_dataframe(program, extra_axes=["elx"], axis_index_map={"elx": 3})
    assert df["ELX"].to_list() == [5.0, 3.0]
    assert state["axes"]["ELX"] == 1.0
    assert state["translation"]["ELX"] == 2.0
    assert "elx" not in state["translation"]
    assert state["symbol_table"]["R1"] == 10


def test_lower_case_axis_identifiers_are_the_axes():
    program = "G1 x1 Y2 F100\nTRANS X5\nX1\nFL[x]=1\nR1=FL[2]\n"
    df, state = nc_to_dataframe(program, axis_identifiers=["x", "y", "z", "f"], axis_index_map={"X": 2})
    assert df.select("X", "Y").rows() == [(1.0, 2.0), (6.0, 2.0)]
    assert state["translation"] == {"X": 5.0, "Y": 0.0, "Z": 0.0, "F": 0.0}
    assert state["symbol_table"]["R1"] == 1


def test_an_extra_axis_without_an_index_is_a_missing_mapping():
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe("FL[elx]=10\n", extra_axes=["elx"])
    assert (excinfo.value.kind, excinfo.value.axis) == ("missing_axis_mapping", "elx")


def test_error_texts_list_the_axes_by_canonical_name():
    with pytest.raises(NcError) as excinfo:
        nc_to_dataframe("G1 X1 F100\n", extra_axes=["elx"], axis_index_map={"AX1": 1})
    assert f"the axes are {DEFAULT_AXES}, ELX " in str(excinfo.value)


def test_an_axis_repeated_as_written_counts_once():
    df, state = nc_to_dataframe("G1 E1 F100\n", extra_axes=["E", "ELX", "ELX"])
    assert df["E"].to_list() == [1.0]
    assert sorted(state["translation"]) == sorted([*DEFAULT_AXES.split(", "), "ELX"])


@pytest.mark.parametrize("call", [nc_to_dataframe, nc_to_batches, nc_to_rows])
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"extra_axes": ["e"]}, "Invalid extra_axes: 'E' and 'e' name the same axis E"),
        ({"extra_axes": ["elx", "ELX"]}, "Invalid extra_axes: 'elx' and 'ELX' name the same axis ELX"),
        ({"axis_identifiers": ["x", "X"]}, "Invalid axis_identifiers: 'x' and 'X' name the same axis X"),
        ({"extra_axes": ["straße"]}, "Invalid extra_axes: 'straße' cannot be an axis name"),
        ({"extra_axes": [""]}, "Invalid extra_axes: '' cannot be an axis name"),
    ],
)
def test_a_bad_axis_name_raises_before_the_run_starts(call, kwargs, message):
    # The stream functions raise from the call itself, with no next().
    with pytest.raises(NcError, match=message) as excinfo:
        call("G1 X1 F100\n", **kwargs)
    assert excinfo.value.kind == "invalid_input"


def test_an_axis_index_map_key_is_ascii_case_folded_only():
    with pytest.raises(NcError, match="'straße' is not an axis"):
        nc_to_dataframe("G1 X1 F100\n", extra_axes=["STRASSE"], axis_index_map={"straße": 1})
