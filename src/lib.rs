//lib.rs
#[macro_use]
extern crate pest_derive;
mod types;

mod arith;
mod axis_settings;
mod block_check;
pub mod block_ids;
mod constants;
mod errors;
pub mod flatten;
mod frame;
mod interpret_rules;
pub mod interpreter;
mod keyword_list;
mod line_driver;
mod modal_groups;
pub mod output;
pub mod source_map;
pub mod start;
mod state;
mod structure_scan;
pub mod subprogram;
mod synchronized_action;
pub mod undeclared;
mod words;
// Only the Python bindings interpret on a worker thread.
#[cfg(any(test, feature = "python"))]
mod worker;

// Unstable research helpers, excluded from normal library/Python builds.
#[cfg(feature = "bench-experiments")]
pub use line_driver::experiments;

#[cfg(feature = "python")]
mod python_bindings {
    use pyo3::exceptions::{PyRuntimeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::pybacked::PyBackedStr;
    use pyo3::types::PyCapsule;
    use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
    use pyo3::wrap_pyfunction;
    use std::collections::HashMap;
    use std::sync::Arc;

    /// One output batch as an Arrow struct array, exported to Python through the
    /// Arrow PyCapsule interface. `pl.DataFrame(obj)` (polars >= 1.3) reads the
    /// `__arrow_c_array__` capsules zero-copy - no `pyarrow`, and no `pyo3-arrow`
    /// (which would drag in numpy/chrono-tz/comfy_table). The struct array's
    /// fields are the table columns; `arrow_array::ffi::to_ffi` produces the two
    /// C structs and the capsule destructors free them if the consumer did not.
    #[pyclass]
    struct ArrowBatch {
        data: arrow_data::ArrayData,
    }

    #[pymethods]
    impl ArrowBatch {
        // The Arrow PyCapsule protocol passes `requested_schema` optionally, and
        // consumers (polars) call it with no args, so it must default to None; we
        // always export our own schema and ignore the request.
        #[pyo3(signature = (requested_schema=None))]
        fn __arrow_c_array__<'py>(
            &self,
            py: Python<'py>,
            requested_schema: Option<Bound<'py, PyAny>>,
        ) -> PyResult<(Bound<'py, PyCapsule>, Bound<'py, PyCapsule>)> {
            let _ = requested_schema;
            let (array, schema) = arrow_array::ffi::to_ffi(&self.data)
                .map_err(|e| PyErr::new::<PyValueError, _>(format!("Arrow FFI export failed: {}", e)))?;
            // Capsule names are fixed by the Arrow C data interface; the boxed
            // FFI struct's Drop runs the Arrow release callback when the consumer
            // has not moved it out.
            let schema_capsule = PyCapsule::new_with_value(py, schema, c"arrow_schema")?;
            let array_capsule = PyCapsule::new_with_value(py, array, c"arrow_array")?;
            Ok((schema_capsule, array_capsule))
        }
    }
    use std::sync::{mpsc, Mutex};

    use crate::axis_settings::AxisSetting;
    use crate::errors::{ErrorLocation, ParsingError};
    use crate::interpreter::{run_batch_stream, run_row_stream, RunOptions, SourceText};
    use crate::output::{is_forward_filled_column, is_string_column, Column, Row, Table, VariableEvents};
    use crate::start::{StartInputs, StartState, VariableValue};
    use crate::state::FinalState;
    use crate::subprogram::{
        Extensions, ExternalError, ExternalIndex, ExternalValue, ExternalVariables, FrameArgument, FrameTerm,
    };
    use crate::types::Value;
    use crate::worker::{Worker, WorkerFailure};

    pyo3::create_exception!(
        _internal,
        NcError,
        PyValueError,
        "NC parse/interpret error. Subclasses ValueError (so `except ValueError` \
         still catches it) and carries the error's source location as data: the \
         `line`, `column`, `context`, and `line_text` attributes (each an int / \
         str, or None when not applicable), plus a stable `kind` string \
         discriminating the error class (e.g. 'unexpected_axis', \
         'undefined_variable') for branching without matching the message. \
         `axis` is the axis an 'unexpected_axis' or 'missing_axis_mapping' \
         error is about, None for other kinds. \
         `undeclared_names` is the per-name summary of an 'undeclared_name' \
         error (a list of dicts), None for other kinds. \
         `str(err)` is the full formatted message as before."
    );

    /// An error crossing the worker channel: the formatted message, the stable
    /// error-kind discriminator, and the structured location, so the consuming
    /// thread can raise an `NcError` carrying all three.
    struct ErrInfo {
        message: String,
        kind: &'static str,
        location: Option<ErrorLocation>,
        definition_file: Option<usize>,
        axis: Option<String>,
        undeclared_names: Option<Vec<crate::undeclared::UndeclaredName>>,
    }

    impl ErrInfo {
        fn from_error(error: &crate::errors::ParsingError) -> Self {
            ErrInfo {
                message: error.to_string(),
                kind: error.kind(),
                location: error.location(),
                definition_file: error.definition_index(),
                axis: error.axis().map(str::to_string),
                undeclared_names: error.undeclared_names().map(<[_]>::to_vec),
            }
        }

        /// Build the Python `NcError`, always setting the `kind` discriminator
        /// and the four location attributes (None when absent) so callers can
        /// read them unconditionally.
        fn into_pyerr(self, py: Python<'_>) -> PyErr {
            let err = NcError::new_err(self.message);
            let value = err.value(py);
            let (line, column, context, line_text) = match self.location {
                Some(l) => (Some(l.line), l.column, l.context, l.line_text),
                None => (None, None, None, None),
            };
            let _ = value.setattr("kind", self.kind);
            let _ = value.setattr("line", line);
            let _ = value.setattr("column", column);
            let _ = value.setattr("context", context);
            let _ = value.setattr("line_text", line_text);
            let _ = value.setattr("definition_file", self.definition_file);
            let _ = value.setattr("axis", self.axis);
            let names = self.undeclared_names.map(|names| {
                let list = PyList::empty(py);
                for name in names {
                    let entry = PyDict::new(py);
                    let _ = entry.set_item("name", name.name);
                    let _ = entry.set_item("line", name.line_no);
                    let _ = entry.set_item("column", (name.col_no != 0).then_some(name.col_no));
                    let _ = entry.set_item("subprogram", (!name.subprogram.is_empty()).then_some(name.subprogram));
                    let _ = entry.set_item("assignments", name.assignments);
                    let _ = entry.set_item("indexed_assignments", name.indexed_assignments);
                    let _ = entry.set_item("reads", name.reads);
                    let _ = list.append(entry);
                }
                list
            });
            let _ = value.setattr("undeclared_names", names);
            err
        }
    }

    /// The interpreter thread of a streaming run.
    type InterpreterWorker = Worker<FinalState, ErrInfo>;

    /// A streaming run as the closure its worker thread executes.
    type Run = Box<dyn FnOnce() -> Result<FinalState, ParsingError> + Send>;

    /// Start `run` on the interpreter thread. This is the one worker body of
    /// the row and batch streams.
    fn spawn_interpreter(run: Run) -> PyResult<InterpreterWorker> {
        Worker::spawn("nc-interpreter", move || match run() {
            Ok(state) => Some(Ok(state)),
            // The consumer hung up: nobody is left to read a result.
            Err(ParsingError::StreamClosed) => None,
            Err(error) => Some(Err(ErrInfo::from_error(&error))),
        })
        .map_err(|e| PyErr::new::<PyValueError, _>(format!("failed to spawn interpreter thread: {}", e)))
    }

    /// Wait for the interpreter thread once its output is exhausted. A run
    /// ends with a final state or an exception, never with neither (#170).
    fn finish_interpreter(py: Python<'_>, worker: InterpreterWorker) -> PyResult<FinalState> {
        py.detach(move || worker.finish()).map_err(|failure| match failure {
            WorkerFailure::Error(info) => info.into_pyerr(py),
            WorkerFailure::Panicked(message) => {
                PyRuntimeError::new_err(format!("the interpreter thread panicked: {message}"))
            }
            WorkerFailure::NoResult => PyRuntimeError::new_err("the interpreter thread ended without a result"),
        })
    }

    /// Resolve the run options on the calling thread, so a bad axis name,
    /// `axis_index_map` key or `iteration_limit` raises before the run starts
    /// (#170, #179). The worker builds its state from the returned value.
    fn run_options(
        py: Python<'_>,
        axis_identifiers: Option<Vec<String>>,
        extra_axes: Option<Vec<String>>,
        iteration_limit: usize,
        axis_index_map: Option<HashMap<String, usize>>,
        allow_undefined_variables: bool,
    ) -> PyResult<RunOptions> {
        RunOptions::resolve(
            axis_identifiers,
            extra_axes,
            iteration_limit,
            axis_index_map,
            allow_undefined_variables,
        )
        .map_err(|error| ErrInfo::from_error(&error).into_pyerr(py))
    }

    /// Render a [`FinalState`] as the Python `.state` dict:
    /// `{axes, symbol_table, translation, rotation, string_table}`. The three numeric
    /// sub-tables become `dict[str, float]`; `string_table` (DEF STRING
    /// variables) becomes `dict[str, str]`. Shared by both iterators.
    fn final_state_to_py<'py>(py: Python<'py>, state: &FinalState) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        dict.set_item("axes", state.axes.clone())?;
        dict.set_item("symbol_table", state.symbol_table.clone())?;
        dict.set_item("translation", state.translation.clone())?;
        dict.set_item("fine_translation", state.fine_translation.clone())?;
        dict.set_item("axis_scale", state.axis_scale.clone())?;
        // Row-major 3x3: machine XYZ = rotation * local XYZ + translation.
        let rotation: Vec<Vec<f64>> = state.rotation.iter().map(|row| row.to_vec()).collect();
        dict.set_item("rotation", rotation)?;
        dict.set_item("string_table", state.string_table.clone())?;
        let g_groups = PyDict::new(py);
        for (group, code) in &state.g_groups {
            g_groups.set_item(group, code)?;
        }
        dict.set_item("g_groups", g_groups)?;
        dict.set_item("feed", state.feed)?;
        dict.set_item("tool", state.tool.clone())?;
        dict.set_item("transformation", state.transformation.clone())?;
        dict.set_item("fgroup", state.fgroup.clone())?;
        for setting in AxisSetting::ALL {
            let values = PyDict::new(py);
            for (axis, value) in &state.axis_settings[setting] {
                values.set_item(axis, value)?;
            }
            dict.set_item(setting.spec().state_key, values)?;
        }
        Ok(dict)
    }

    fn input_error(message: String) -> PyErr {
        PyErr::new::<PyValueError, _>(message)
    }

    /// One `variables` value: bool before int, since a Python bool is an int.
    fn variable_value(name: &str, value: &Bound<'_, PyAny>) -> PyResult<VariableValue> {
        if value.is_instance_of::<PyBool>() {
            Ok(VariableValue::Bool(value.extract()?))
        } else if value.is_instance_of::<PyInt>() {
            value
                .extract::<i64>()
                .map(VariableValue::Int)
                .map_err(|_| input_error(format!("variables['{name}'] is an integer out of range")))
        } else if value.is_instance_of::<PyFloat>() {
            Ok(VariableValue::Real(value.extract()?))
        } else if value.is_instance_of::<PyString>() {
            Ok(VariableValue::Text(value.extract()?))
        } else {
            Err(input_error(format!(
                "variables['{name}'] must be a float, int, bool or str, not {}",
                value.get_type().name()?
            )))
        }
    }

    fn number_items(value: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<(String, f64)>> {
        let dict = value
            .cast::<PyDict>()
            .map_err(|_| input_error(format!("start['{field}'] must be a dict of numbers")))?;
        dict.iter()
            .map(|(key, value)| {
                let key: String = key.extract()?;
                let number = value
                    .extract::<f64>()
                    .map_err(|_| input_error(format!("start['{field}']['{key}'] must be a number")))?;
                Ok((key, number))
            })
            .collect()
    }

    fn string_items(value: &Bound<'_, PyAny>, field: &str) -> PyResult<Vec<(String, String)>> {
        let dict = value
            .cast::<PyDict>()
            .map_err(|_| input_error(format!("start['{field}'] must be a dict of strings")))?;
        dict.iter()
            .map(|(key, value)| {
                let key: String = key.extract()?;
                let text = value
                    .extract::<String>()
                    .map_err(|_| input_error(format!("start['{field}']['{key}'] must be a str")))?;
                Ok((key, text))
            })
            .collect()
    }

    /// The `start` dict, in the shape of the returned `state` dict.
    fn start_state(start: &Bound<'_, PyDict>) -> PyResult<StartState> {
        let mut state = StartState::default();
        for (key, value) in start.iter() {
            let key: String = key.extract()?;
            if let Some(setting) = AxisSetting::from_state_key(&key) {
                state.axis_settings[setting] = number_items(&value, &key)?;
                continue;
            }
            match key.as_str() {
                "axes" => state.axes = number_items(&value, &key)?,
                "translation" => state.translation = number_items(&value, &key)?,
                "fine_translation" => state.fine_translation = number_items(&value, &key)?,
                "axis_scale" => state.axis_scale = number_items(&value, &key)?,
                "symbol_table" => state.symbol_table = number_items(&value, &key)?,
                "string_table" => state.string_table = string_items(&value, &key)?,
                "g_groups" => state.g_groups = string_items(&value, &key)?,
                "feed" => {
                    state.feed = value
                        .extract::<Option<f64>>()
                        .map_err(|_| input_error("start['feed'] must be a number or None".to_string()))?
                }
                "tool" => {
                    state.tool = if value.is_none() {
                        None
                    } else if let Ok(text) = value.extract::<String>() {
                        Some(text)
                    } else {
                        let number = value
                            .extract::<f64>()
                            .map_err(|_| input_error("start['tool'] must be a str, a number or None".to_string()))?;
                        Some(crate::output::tool_number_text(number))
                    }
                }
                "transformation" => {
                    state.transformation = value
                        .extract::<Option<String>>()
                        .map_err(|_| input_error("start['transformation'] must be a str or None".to_string()))?
                }
                "fgroup" => {
                    state.fgroup = value
                        .extract::<Option<String>>()
                        .map_err(|_| input_error("start['fgroup'] must be a str or None".to_string()))?
                }
                "rotation" => {
                    let rows = value
                        .extract::<Vec<Vec<f64>>>()
                        .map_err(|_| input_error("start['rotation'] must be a 3x3 list of numbers".to_string()))?;
                    if rows.len() != 3 || rows.iter().any(|row| row.len() != 3) {
                        return Err(input_error("start['rotation'] must be a 3x3 list of numbers".to_string()));
                    }
                    let mut rotation = [[0.0; 3]; 3];
                    for (i, row) in rows.iter().enumerate() {
                        rotation[i].copy_from_slice(row);
                    }
                    state.rotation = Some(rotation);
                }
                other => {
                    return Err(input_error(format!(
                        "start has an unknown key '{other}' (expected axes, translation, fine_translation, rotation, symbol_table, string_table, g_groups, feed, tool, transformation, fgroup, {})",
                        crate::axis_settings::state_keys()
                    )))
                }
            }
        }
        Ok(state)
    }

    /// Collect `definitions`, `variables` and `start` before the worker starts,
    /// so a malformed argument raises at the call.
    fn start_inputs(
        definitions: Option<Vec<String>>,
        variables: Option<&Bound<'_, PyDict>>,
        start: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<StartInputs> {
        let variables = match variables {
            Some(dict) => dict
                .iter()
                .map(|(key, value)| {
                    let name: String = key
                        .extract()
                        .map_err(|_| input_error("variables keys must be str".to_string()))?;
                    let value = variable_value(&name, &value)?;
                    Ok((name, value))
                })
                .collect::<PyResult<Vec<_>>>()?,
            None => Vec::new(),
        };
        Ok(StartInputs {
            definitions: definitions.unwrap_or_default(),
            variables,
            start: start.map(start_state).transpose()?,
        })
    }

    /// Build one Arrow [`RecordBatch`](arrow::record_batch::RecordBatch) directly
    /// from an output [`Table`], in column order. Each [`Column`] becomes an Arrow
    /// array straight from its `Vec` (a `Vec<Option<f64>>` -> Float64,
    /// `Vec<Option<i64>>` -> Int64, `Vec<Option<String>>` -> Utf8, list-of-strings
    /// -> `List(Utf8)`) - a bulk copy into an Arrow buffer with a validity bitmap,
    /// never a per-element Python object. The batch is handed to Python by
    /// [`table_to_arrow_batch`] as a zero-copy Arrow C-stream (PyCapsule); the
    /// Python side wraps it with `pl.DataFrame(...)`. Every field is nullable so
    /// batches with different null patterns keep one schema.
    fn table_to_record_batch(table: Table) -> PyResult<arrow_array::RecordBatch> {
        use arrow_array::builder::{ListBuilder, StringBuilder};
        use arrow_array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
        use arrow_schema::{DataType, Field, Schema};

        let mut fields: Vec<Field> = Vec::with_capacity(table.columns.len());
        let mut arrays: Vec<ArrayRef> = Vec::with_capacity(table.columns.len());
        for (name, column) in table.columns {
            if let Some(categories) = crate::modal_groups::g_group_values(&name) {
                let (field, array) = g_group_code_array(&name, categories, column)?;
                fields.push(field);
                arrays.push(array);
                continue;
            }
            let (data_type, array): (DataType, ArrayRef) = match column {
                Column::Float(v) => (DataType::Float64, Arc::new(Float64Array::from(v))),
                Column::Int(v) => (DataType::Int64, Arc::new(Int64Array::from(v))),
                Column::Str(v) => (
                    DataType::Utf8,
                    // FromIterator<Option<S: AsRef<str>>>: None -> null, one bulk
                    // build of the offset + value buffers.
                    Arc::new(v.into_iter().collect::<StringArray>()),
                ),
                Column::Dict(column) => {
                    // Same Utf8 array as a `Column::Str`, written from the codes.
                    let lengths: Vec<usize> = column.values.iter().map(String::len).collect();
                    let bytes: usize = column.codes.iter().filter_map(|&code| lengths.get(code as usize)).sum();
                    let mut builder = StringBuilder::with_capacity(column.codes.len(), bytes);
                    for &code in &column.codes {
                        match column.values.get(code as usize) {
                            Some(value) => builder.append_value(value),
                            None => builder.append_null(),
                        }
                    }
                    (DataType::Utf8, Arc::new(builder.finish()))
                }
                Column::StrList(v) => {
                    let values_cap: usize = v.iter().filter_map(|c| c.as_ref()).map(|l| l.len()).sum();
                    let mut builder = ListBuilder::with_capacity(StringBuilder::new(), v.len())
                        .with_field(Arc::new(Field::new("item", DataType::Utf8, false)));
                    let _ = values_cap;
                    for cell in v {
                        match cell {
                            Some(list) => {
                                for s in list {
                                    builder.values().append_value(s);
                                }
                                builder.append(true);
                            }
                            // Typed builder pins the dtype to List(Utf8) even for an
                            // all-null batch, so batches keep one schema.
                            None => builder.append(false),
                        }
                    }
                    let array = builder.finish();
                    (array.data_type().clone(), Arc::new(array))
                }
            };
            fields.push(Field::new(name.as_str(), data_type, true));
            arrays.push(array);
        }
        let schema = Arc::new(Schema::new(fields));
        RecordBatch::try_new(schema, arrays)
            .map_err(|e| PyErr::new::<PyValueError, _>(format!("failed to build RecordBatch: {}", e)))
    }

    /// One G-group column as UInt8 indices into the group's command list in
    /// manual order, which the Python wrapper casts to that group's `pl.Enum`.
    /// Plain codes, because polars imports an Arrow dictionary by looking up
    /// every row's string, about 15 times slower than the integer cast. A value
    /// outside the list is an error, never a null.
    fn g_group_code_array(
        name: &str,
        categories: &'static [&'static str],
        column: Column,
    ) -> PyResult<(arrow_schema::Field, arrow_array::ArrayRef)> {
        use arrow_array::UInt8Array;
        use arrow_schema::{DataType, Field};

        let codes: UInt8Array = crate::output::g_group_codes(name, categories, &column)
            .map_err(PyErr::new::<PyValueError, _>)?
            .into();
        Ok((Field::new(name, DataType::UInt8, true), Arc::new(codes)))
    }

    /// [`table_to_record_batch`] as an [`ArrowBatch`] the Python side receives
    /// through the Arrow PyCapsule interface (`__arrow_c_array__`) - a zero-copy
    /// handoff turned into a `polars.DataFrame` with `pl.DataFrame(...)`, needing
    /// neither `pyarrow` nor a matching polars version. A `RecordBatch` is a
    /// struct array; converting once here means each export is a cheap
    /// `to_ffi`. Shared by `nc_to_dataframe` (via the batch concat) and
    /// `NcBatchIterator` (one batch).
    fn table_to_arrow_batch(table: Table) -> PyResult<ArrowBatch> {
        use arrow_array::Array;
        let struct_array = arrow_array::StructArray::from(table_to_record_batch(table)?);
        Ok(ArrowBatch {
            data: struct_array.into_data(),
        })
    }

    /// The program for a run: the file at `input` when `input_is_path`, else
    /// the Python str itself, shared without a copy.
    fn source_text(input: PyBackedStr, input_is_path: bool) -> PyResult<SourceText> {
        if input_is_path {
            let text = std::fs::read_to_string(&*input)
                .map_err(|e| PyErr::new::<PyValueError, _>(format!("Error reading input file '{}': {}", input, e)))?;
            Ok(SourceText::from(text))
        } else {
            Ok(SourceText::new(input))
        }
    }

    /// The row stream of `nc_to_rows`: the receiving end of a bounded channel
    /// of finished rows, and the run that fills it.
    #[allow(clippy::too_many_arguments)]
    fn row_stream(
        input: SourceText,
        inputs: StartInputs,
        options: RunOptions,
        flatten_tolerance: Option<f64>,
        comment_rows: bool,
    ) -> (mpsc::Receiver<Row>, Run) {
        let (row_sender, row_receiver) = mpsc::sync_channel::<Row>(1024);
        let run: Run = Box::new(move || {
            run_row_stream(
                input,
                Some(&inputs),
                options,
                flatten_tolerance,
                comment_rows,
                row_sender,
            )
            .map(|state| state.final_state())
        });
        (row_receiver, run)
    }

    /// The batch stream of `nc_to_batches`: the run builds whole columnar
    /// batches and pushes each completed [`Table`] into a small bounded channel
    /// (a cap of a few batches keeps memory bounded while letting one batch
    /// build while another is consumed).
    #[allow(clippy::too_many_arguments)]
    fn batch_stream(
        py: Python<'_>,
        input: SourceText,
        batch_size: usize,
        inputs: StartInputs,
        options: RunOptions,
        disable_forward_fill: bool,
        flatten_tolerance: Option<f64>,
        emit_line_no: bool,
        include_variables: bool,
        subprograms: HashMap<String, String>,
        external_names: Option<Vec<String>>,
        m_functions: HashMap<u32, String>,
        required_subprograms: Vec<String>,
        stop_on_setal: bool,
        defer_rows: bool,
        include_frame: bool,
        work_offsets: Option<HashMap<String, [f64; 6]>>,
        include_frame_events: bool,
        include_undeclared_names: bool,
        allow_undeclared_assignments: bool,
        comment_rows: bool,
        include_block_ids: bool,
    ) -> PyResult<(mpsc::Receiver<WorkerMessage>, mpsc::Receiver<VariableEvents>, Run)> {
        // A cap of 3 lets the worker build one batch ahead while the consumer
        // converts the previous one to a polars DataFrame, without unbounded
        // buffering.
        let (batch_sender, batch_receiver) = mpsc::sync_channel::<WorkerMessage>(3);
        let external = external_names.map(|names| {
            let provider: Box<dyn ExternalVariables> = Box::new(ChannelProvider {
                sender: batch_sender.clone(),
            });
            (names, provider)
        });
        let work_offsets = work_offsets
            .map(|rows| {
                let mut table = HashMap::new();
                for (key, pose) in rows {
                    let code = crate::modal_groups::normalize_g_command(&key.to_uppercase());
                    let problem = if !matches!(
                        crate::modal_groups::classify_g_command(&code),
                        Some(("gg08_work_offset", _))
                    ) {
                        Some("is not a settable work offset (G500, G54-G57, G505-G599)")
                    } else if pose.iter().any(|v| !v.is_finite()) {
                        Some("has a value that is not finite")
                    } else if code == "G500" && pose != [0.0; 6] {
                        Some("must be all zeros, because G500 is the reference frame")
                    } else if table.contains_key(&code) {
                        Some("names an offset that another key already names")
                    } else {
                        None
                    };
                    if let Some(problem) = problem {
                        return Err(PyValueError::new_err(format!("work_offsets entry {key} {problem}")));
                    }
                    table.insert(code, pose);
                }
                Ok(table)
            })
            .transpose()?;
        let extensions = Extensions {
            work_offsets,
            subprograms,
            external,
            m_functions,
            required_subprograms,
            stop_on_setal,
            defer_rows,
            include_frame,
            include_frame_events,
            include_undeclared_names,
            reject_undeclared_assignments: !allow_undeclared_assignments,
            omit_comment_rows: !comment_rows,
            include_block_ids,
        };
        // Checked here, on the calling thread, so a bad name raises before the run starts.
        let extensions = extensions
            .checked()
            .map_err(|error| ErrInfo::from_error(&error).into_pyerr(py))?;
        // Variable-change events are a small sparse side-table sent once at the
        // end; an unbounded channel so the worker never blocks emitting them
        // (they are only read after the batch stream is drained).
        let (events_sender, events_receiver) = mpsc::channel::<VariableEvents>();

        let run: Run = Box::new(move || {
            run_batch_stream(
                input,
                Some(&inputs),
                options,
                disable_forward_fill,
                flatten_tolerance,
                batch_size,
                emit_line_no,
                Box::new(move |table| batch_sender.send(WorkerMessage::Batch(table)).map_err(|_| ())),
                include_variables,
                events_sender,
                extensions,
            )
            .map(|state| state.final_state())
        });
        Ok((batch_receiver, events_receiver, run))
    }

    /// What the interpreter thread sends the batch iterator: a finished batch,
    /// or an external-variable access it waits on. One channel keeps them in
    /// program order.
    enum WorkerMessage {
        Batch(Table),
        Read {
            name: String,
            indices: Vec<ExternalIndex>,
            reply: mpsc::SyncSender<Result<f64, String>>,
        },
        ReadText {
            name: String,
            indices: Vec<ExternalIndex>,
            reply: mpsc::SyncSender<Result<String, String>>,
        },
        ReadValue {
            name: String,
            indices: Vec<ExternalIndex>,
            reply: mpsc::SyncSender<Result<ExternalValue, String>>,
        },
        Write {
            name: String,
            indices: Vec<ExternalIndex>,
            value: f64,
            reply: mpsc::SyncSender<Result<(), String>>,
        },
        WriteFrame {
            name: String,
            indices: Vec<ExternalIndex>,
            frame: Vec<FrameTerm>,
            reply: mpsc::SyncSender<Result<(), String>>,
        },
    }

    /// The interpreter-thread end of the Python provider: forwards each access
    /// to the consumer thread and blocks until it answers.
    struct ChannelProvider {
        sender: mpsc::SyncSender<WorkerMessage>,
    }

    impl ChannelProvider {
        fn ask<T>(&self, message: WorkerMessage, reply: mpsc::Receiver<Result<T, String>>) -> Result<T, ExternalError> {
            self.sender.send(message).map_err(|_| ExternalError::Closed)?;
            match reply.recv() {
                Ok(Ok(value)) => Ok(value),
                Ok(Err(message)) => Err(ExternalError::Failed(message)),
                Err(_) => Err(ExternalError::Closed),
            }
        }
    }

    impl ExternalVariables for ChannelProvider {
        fn read(&mut self, name: &str, indices: &[ExternalIndex]) -> Result<f64, ExternalError> {
            let (reply, answer) = mpsc::sync_channel(1);
            self.ask(
                WorkerMessage::Read {
                    name: name.to_string(),
                    indices: indices.to_vec(),
                    reply,
                },
                answer,
            )
        }

        fn write(&mut self, name: &str, indices: &[ExternalIndex], value: f64) -> Result<(), ExternalError> {
            let (reply, answer) = mpsc::sync_channel(1);
            self.ask(
                WorkerMessage::Write {
                    name: name.to_string(),
                    indices: indices.to_vec(),
                    value,
                    reply,
                },
                answer,
            )
        }

        fn read_text(&mut self, name: &str, indices: &[ExternalIndex]) -> Result<String, ExternalError> {
            let (reply, answer) = mpsc::sync_channel(1);
            self.ask(
                WorkerMessage::ReadText {
                    name: name.to_string(),
                    indices: indices.to_vec(),
                    reply,
                },
                answer,
            )
        }

        fn read_value(&mut self, name: &str, indices: &[ExternalIndex]) -> Result<ExternalValue, ExternalError> {
            let (reply, answer) = mpsc::sync_channel(1);
            self.ask(
                WorkerMessage::ReadValue {
                    name: name.to_string(),
                    indices: indices.to_vec(),
                    reply,
                },
                answer,
            )
        }

        fn write_frame(
            &mut self,
            name: &str,
            indices: &[ExternalIndex],
            frame: &[FrameTerm],
        ) -> Result<(), ExternalError> {
            let (reply, answer) = mpsc::sync_channel(1);
            self.ask(
                WorkerMessage::WriteFrame {
                    name: name.to_string(),
                    indices: indices.to_vec(),
                    frame: frame.to_vec(),
                    reply,
                },
                answer,
            )
        }
    }

    /// A frame chain as the Python provider receives it:
    /// `[("CTRANS", ("X", 10.0)), ("CROT", ("Z", 90.0))]`.
    fn frame_to_py<'py>(py: Python<'py>, frame: &[FrameTerm]) -> PyResult<Bound<'py, PyList>> {
        let terms: Vec<Py<PyAny>> = frame
            .iter()
            .map(|term| {
                let arguments: Vec<Py<PyAny>> = term
                    .arguments
                    .iter()
                    .map(|argument| {
                        Ok(match argument {
                            FrameArgument::Axis(a) => a.into_pyobject(py)?.into_any().unbind(),
                            FrameArgument::Number(n) => n.into_pyobject(py)?.into_any().unbind(),
                        })
                    })
                    .collect::<PyResult<_>>()?;
                Ok((term.function.as_str(), PyTuple::new(py, arguments)?)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind())
            })
            .collect::<PyResult<_>>()?;
        PyList::new(py, terms)
    }

    /// The index tuple handed to the Python provider: ints and axis names.
    fn indices_to_py<'py>(py: Python<'py>, indices: &[ExternalIndex]) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<Py<PyAny>> = indices
            .iter()
            .map(|index| {
                Ok(match index {
                    ExternalIndex::Int(i) => i.into_pyobject(py)?.into_any().unbind(),
                    ExternalIndex::Name(n) => n.into_pyobject(py)?.into_any().unbind(),
                })
            })
            .collect::<PyResult<_>>()?;
        PyTuple::new(py, items)
    }

    /// Iterator over interpreted rows: `next()` yields
    /// `(line_no, {column: value})` while the interpreter runs on a worker
    /// thread behind a bounded channel. Dropping the iterator hangs up the
    /// channel and aborts interpretation; note that in Python, breaking out
    /// of a loop only drops it when no other reference keeps it alive.
    #[pyclass]
    struct NcRowIterator {
        rows: Option<Mutex<mpsc::Receiver<crate::output::Row>>>,
        /// The interpreter thread, until the run has ended.
        worker: Option<InterpreterWorker>,
        /// Running forward-fill values, keyed by interned column name.
        fill: HashMap<&'static str, Value>,
        forward_fill: bool,
        include_variables: bool,
        state: Option<FinalState>,
    }

    impl NcRowIterator {
        /// Convert one cell with the same name-based typing as the batch
        /// table (N: int, M: list[str], string columns: str, rest: float).
        fn cell_to_py(py: Python<'_>, name: &str, value: &Value) -> PyResult<Py<PyAny>> {
            let object = if name == "N" {
                match value {
                    Value::Str(s) => s
                        .parse::<i64>()
                        .ok()
                        .or_else(|| s.parse::<f64>().ok().map(|v| v as i64))
                        .into_pyobject(py)?
                        .into_any()
                        .unbind(),
                    Value::Float(f) => (*f as i64).into_pyobject(py)?.into_any().unbind(),
                    Value::StrList(l) => PyList::new(py, l)?.into_any().unbind(),
                }
            } else if name == "M" {
                match value {
                    Value::StrList(l) => PyList::new(py, l)?.into_any().unbind(),
                    Value::Str(s) => PyList::new(py, [s])?.into_any().unbind(),
                    Value::Float(f) => PyList::new(py, [f.to_string()])?.into_any().unbind(),
                }
            } else if is_string_column(name) {
                match value {
                    Value::Str(s) => s.into_pyobject(py)?.into_any().unbind(),
                    Value::Float(f) => f.to_string().into_pyobject(py)?.into_any().unbind(),
                    Value::StrList(l) => PyList::new(py, l)?.into_any().unbind(),
                }
            } else {
                match value {
                    Value::Float(f) => f.into_pyobject(py)?.into_any().unbind(),
                    Value::Str(s) => s.parse::<f64>().ok().into_pyobject(py)?.into_any().unbind(),
                    Value::StrList(l) => PyList::new(py, l)?.into_any().unbind(),
                }
            };
            Ok(object)
        }

        fn new(rows: mpsc::Receiver<Row>, run: Run, forward_fill: bool, include_variables: bool) -> PyResult<Self> {
            Ok(NcRowIterator {
                rows: Some(Mutex::new(rows)),
                worker: Some(spawn_interpreter(run)?),
                fill: HashMap::new(),
                forward_fill,
                include_variables,
                state: None,
            })
        }

        fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
            if let Some(worker) = self.worker.take() {
                self.state = Some(finish_interpreter(py, worker)?);
            }
            Ok(())
        }

        /// The tuple `next()` yields for `row`, or `None` for a row the
        /// stream leaves out.
        fn row_item(&mut self, py: Python<'_>, row: Row) -> PyResult<Option<Py<PyAny>>> {
            // Blocks that only assigned variables have no output
            // cells; the batch table drops them, so the default
            // stream does too.
            if row.cells.is_empty() && !self.include_variables {
                return Ok(None);
            }
            let dict = PyDict::new(py);
            // A variable-only row stays an empty dict: it is a
            // state event, not an output row, so it is not
            // forward-filled into a fake duplicate of the
            // previous position.
            if !row.cells.is_empty() {
                if self.forward_fill {
                    for (&key, value) in row.cells.iter() {
                        if is_forward_filled_column(key) {
                            self.fill.insert(key, value.clone());
                        }
                    }
                }
                // Forward-filled columns first, then the row's own
                // values (its fillable ones are already in `fill`).
                for (&key, value) in &self.fill {
                    dict.set_item(key, Self::cell_to_py(py, key, value)?)?;
                }
                for (&key, value) in row.cells.iter() {
                    if !self.forward_fill || !is_forward_filled_column(key) {
                        dict.set_item(key, Self::cell_to_py(py, key, value)?)?;
                    }
                }
            }
            let item = if self.include_variables {
                // Last write wins when a block assigns the same
                // variable twice; replaying these dicts row by row
                // reconstructs the symbol table at any point.
                let variables = PyDict::new(py);
                for (key, value) in &row.variable_changes {
                    variables.set_item(key, *value)?;
                }
                (row.line_no, dict, variables).into_pyobject(py)?.into_any().unbind()
            } else {
                (row.line_no, dict).into_pyobject(py)?.into_any().unbind()
            };
            Ok(Some(item))
        }
    }

    #[pymethods]
    impl NcRowIterator {
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
            loop {
                let Some(mutex) = self.rows.take() else {
                    return Ok(None);
                };
                // The receiver moves into the detached closure (an owned
                // Receiver is Send) and back out, releasing the GIL while
                // blocked on the channel.
                let receiver = mutex.into_inner().expect("row receiver mutex poisoned");
                let (received, receiver) = py.detach(move || {
                    let received = receiver.recv();
                    (received, receiver)
                });
                if received.is_ok() {
                    self.rows = Some(Mutex::new(receiver));
                }
                match received {
                    Ok(row) => match self.row_item(py, row) {
                        Ok(Some(item)) => return Ok(Some(item)),
                        Ok(None) => continue,
                        Err(error) => {
                            // Hang up on the worker, so a later `next()` stops and does not skip this row.
                            self.rows = None;
                            if let Some(worker) = self.worker.take() {
                                py.detach(move || worker.abandon());
                            }
                            return Err(error);
                        }
                    },
                    // Channel closed: interpretation finished (or failed).
                    Err(_) => {
                        self.rows = None;
                        self.finish(py)?;
                        return Ok(None);
                    }
                }
            }
        }

        /// The final interpreter state
        /// (`{axes, symbol_table, translation, rotation, string_table, g_groups, feed, tool, transformation, fgroup, fgref, acc, jerklim, velolim}`), available once
        /// the iterator is exhausted.
        #[getter]
        fn state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
            self.state.as_ref().map(|s| final_state_to_py(py, s)).transpose()
        }
    }

    /// Interpret an NC program lazily: returns an iterator of
    /// `(line_no, row_dict)` — or `(line_no, row_dict, variables_dict)` when
    /// `include_variables` is set — produced by the interpreter running on a
    /// worker thread. Rows are forward-filled like the batch DataFrame
    /// unless `forward_fill` is false.
    #[pyfunction]
    #[pyo3(signature = (input, definitions = None, variables = None, start = None, axis_identifiers = None, extra_axes = None, iteration_limit = 10000, forward_fill = true, include_variables = false, axis_index_map = None, allow_undefined_variables = false, input_is_path = false, flatten_tolerance = None, comment_rows = true))]
    #[allow(clippy::too_many_arguments)]
    fn nc_to_rows(
        input: PyBackedStr,
        definitions: Option<Vec<String>>,
        variables: Option<Bound<'_, PyDict>>,
        start: Option<Bound<'_, PyDict>>,
        axis_identifiers: Option<Vec<String>>,
        extra_axes: Option<Vec<String>>,
        iteration_limit: usize,
        forward_fill: bool,
        include_variables: bool,
        axis_index_map: Option<HashMap<String, usize>>,
        allow_undefined_variables: bool,
        input_is_path: bool,
        flatten_tolerance: Option<f64>,
        comment_rows: bool,
        py: Python<'_>,
    ) -> PyResult<NcRowIterator> {
        // When `input_is_path` is set, `input` is a filesystem path: read the
        // program here, before the worker spawns, so a missing file surfaces
        // as an immediate, clean error. Otherwise the worker borrows the
        // Python str's UTF-8 buffer for the run instead of copying it.
        let input = source_text(input, input_is_path)?;
        let inputs = start_inputs(definitions, variables.as_ref(), start.as_ref())?;
        let options = run_options(
            py,
            axis_identifiers,
            extra_axes,
            iteration_limit,
            axis_index_map,
            allow_undefined_variables,
        )?;
        let (rows, run) = row_stream(input, inputs, options, flatten_tolerance, comment_rows);
        NcRowIterator::new(rows, run, forward_fill, include_variables)
    }

    /// Iterator over columnar batches: `next()` returns an Arrow record batch
    /// (via `pyo3-arrow`'s PyCapsule export) for up to `batch_size` output rows,
    /// built column-wise in Rust, while the interpreter runs on a worker thread
    /// behind a bounded channel. Memory stays bounded by the batch size.
    /// A `BatchBuilder` carries forward-fill state and the growing canonical
    /// column set across batches, so concatenating the batches reconstructs the
    /// whole-file `nc_to_dataframe` table.
    #[pyclass]
    struct NcBatchIterator {
        batches: Option<Mutex<mpsc::Receiver<WorkerMessage>>>,
        /// The Python provider answering external-variable accesses.
        external: Option<Py<PyAny>>,
        /// The interpreter thread, until the run has ended.
        worker: Option<InterpreterWorker>,
        /// Set at construction only when `include_variables`; drained at finish
        /// into `variable_events`.
        events: Option<Mutex<mpsc::Receiver<VariableEvents>>>,
        state: Option<FinalState>,
        /// The sparse variable-change side-table, available once exhausted.
        /// `None` unless `include_variables` was set.
        variable_events: Option<VariableEvents>,
    }

    impl NcBatchIterator {
        fn provider<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
            self.external
                .as_ref()
                .map(|provider| provider.bind(py).clone())
                .ok_or_else(|| PyErr::new::<PyValueError, _>("external variable access without a provider"))
        }

        /// Answer the interpreter thread. A failed answer (a provider exception,
        /// or a value that does not convert) ends the run: the worker is
        /// released with a failure and the exception propagates to the caller
        /// of `next()` unchanged.
        fn reply<T>(
            &mut self,
            py: Python<'_>,
            reply: mpsc::SyncSender<Result<T, String>>,
            answer: PyResult<T>,
        ) -> PyResult<()> {
            match answer {
                Ok(value) => {
                    let _ = reply.send(Ok(value));
                    Ok(())
                }
                Err(error) => {
                    let _ = reply.send(Err(error.to_string()));
                    Err(self.end_run(py, error))
                }
            }
        }

        /// End the run because `error` is raised from `next()`: hang up on
        /// the worker and wait for it, so this error is the one the caller
        /// sees and a later `next()` just stops.
        fn end_run(&mut self, py: Python<'_>, error: PyErr) -> PyErr {
            self.batches = None;
            self.events = None;
            if let Some(worker) = self.worker.take() {
                py.detach(move || worker.abandon());
            }
            error
        }

        fn new(
            batches: mpsc::Receiver<WorkerMessage>,
            external: Option<Py<PyAny>>,
            events: Option<mpsc::Receiver<VariableEvents>>,
            run: Run,
        ) -> PyResult<Self> {
            Ok(NcBatchIterator {
                batches: Some(Mutex::new(batches)),
                external,
                worker: Some(spawn_interpreter(run)?),
                events: events.map(Mutex::new),
                state: None,
                variable_events: None,
            })
        }

        fn finish(&mut self, py: Python<'_>) -> PyResult<()> {
            let Some(worker) = self.worker.take() else {
                return Ok(());
            };
            self.state = Some(finish_interpreter(py, worker)?);
            // The worker sent the events (once) before it ended, so they are
            // already queued on the unbounded channel.
            if let Some(events) = self.events.take() {
                let receiver = events.into_inner().expect("events receiver mutex poisoned");
                if let Ok(ev) = receiver.try_recv() {
                    self.variable_events = Some(ev);
                }
            }
            Ok(())
        }
    }

    #[pymethods]
    impl NcBatchIterator {
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
            loop {
                let Some(mutex) = self.batches.take() else {
                    // The channel closed on a previous call (its final batch was
                    // already yielded); finalize now - capture the state or raise
                    // the interpreter's error, mirroring nc_to_rows.
                    self.finish(py)?;
                    return Ok(None);
                };
                // Wait for the next message with the GIL released; the owned
                // Receiver moves into the detached closure and back out. The worker
                // built the columnar `Table` already (off this thread), so all that
                // remains here is converting it to a polars DataFrame below.
                let receiver = mutex.into_inner().expect("batch receiver mutex poisoned");
                let (received, receiver) = py.detach(move || {
                    let received = receiver.recv();
                    (received, receiver)
                });
                let message = match received {
                    Ok(message) => {
                        self.batches = Some(Mutex::new(receiver));
                        message
                    }
                    // Channel closed: interpretation is done (or failed). Capture
                    // the final state / raise the error.
                    Err(_) => {
                        self.batches = None;
                        self.finish(py)?;
                        return Ok(None);
                    }
                };
                // An access is answered here, on the consumer's thread, after
                // every batch that precedes it was returned from `next()`.
                match message {
                    WorkerMessage::Batch(table) => {
                        return table_to_arrow_batch(table)
                            .and_then(|batch| Ok(Some(Py::new(py, batch)?.into_any())))
                            .map_err(|error| self.end_run(py, error));
                    }
                    WorkerMessage::Read { name, indices, reply } => {
                        let answer = self
                            .provider(py)
                            .and_then(|provider| provider.call_method1("read", (name, indices_to_py(py, &indices)?)))
                            .and_then(|value| value.extract::<f64>());
                        self.reply(py, reply, answer)?;
                    }
                    WorkerMessage::ReadText { name, indices, reply } => {
                        let answer = self
                            .provider(py)
                            .and_then(|provider| provider.call_method1("read", (name, indices_to_py(py, &indices)?)))
                            .and_then(|value| value.extract::<String>());
                        self.reply(py, reply, answer)?;
                    }
                    WorkerMessage::ReadValue { name, indices, reply } => {
                        let answer = self
                            .provider(py)
                            .and_then(|provider| provider.call_method1("read", (name, indices_to_py(py, &indices)?)))
                            .and_then(|value| match value.extract::<String>() {
                                Ok(text) => Ok(ExternalValue::Text(text)),
                                Err(_) => value.extract::<f64>().map(ExternalValue::Number),
                            });
                        self.reply(py, reply, answer)?;
                    }
                    WorkerMessage::WriteFrame {
                        name,
                        indices,
                        frame,
                        reply,
                    } => {
                        let answer = self
                            .provider(py)
                            .and_then(|provider| {
                                let arguments = (name, indices_to_py(py, &indices)?, frame_to_py(py, &frame)?);
                                provider.call_method1("write", arguments)
                            })
                            .map(|_| ());
                        self.reply(py, reply, answer)?;
                    }
                    WorkerMessage::Write {
                        name,
                        indices,
                        value,
                        reply,
                    } => {
                        let answer = self
                            .provider(py)
                            .and_then(|provider| {
                                provider.call_method1("write", (name, indices_to_py(py, &indices)?, value))
                            })
                            .map(|_| ());
                        self.reply(py, reply, answer)?;
                    }
                }
            }
        }

        /// The final interpreter state
        /// (`{axes, symbol_table, translation, rotation, string_table, g_groups, feed, tool, transformation, fgroup, fgref, acc, jerklim, velolim}`), available once
        /// the iterator is exhausted.
        #[getter]
        fn state<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
            self.state.as_ref().map(|s| final_state_to_py(py, s)).transpose()
        }

        /// The sparse variable-change events (`include_variables=True`) as an
        /// Arrow record batch with columns `row_idx` (Int64, the output-row
        /// index the change is seen at), `name_id` (Int64, index into
        /// `variable_names`) and `value` (Float64). `None` when the iterator was
        /// created without `include_variables`. Available once exhausted.
        /// `pl.DataFrame(it.variable_events)` wraps it zero-copy.
        #[getter]
        fn variable_events(&self) -> PyResult<Option<ArrowBatch>> {
            self.variable_events
                .as_ref()
                .map(|ev| table_to_arrow_batch(ev.to_table()))
                .transpose()
        }

        /// The variable names `name_id` indexes into (in first-seen order).
        /// `None` unless `include_variables` was set; available once exhausted.
        #[getter]
        fn variable_names(&self) -> Option<Vec<String>> {
            self.variable_events.as_ref().map(|ev| ev.names.clone())
        }

        /// The sparse frame-change table as an Arrow record batch: `row_idx`,
        /// `line_no`, `kind` and the twelve `frame_*` values after each change.
        /// `None` unless `include_frame_events` was set; available once exhausted.
        #[getter]
        fn frame_events(&self) -> PyResult<Option<ArrowBatch>> {
            self.state
                .as_ref()
                .and_then(|state| state.frame_events.as_ref())
                .map(|events| table_to_arrow_batch(events.to_table()))
                .transpose()
        }

        /// The names assigned without a declaration as an Arrow record batch,
        /// one row per name. `None` unless the run collected them; available
        /// once exhausted.
        #[getter]
        fn undeclared_names(&self) -> PyResult<Option<ArrowBatch>> {
            self.state
                .as_ref()
                .and_then(|state| state.undeclared_names.as_ref())
                .map(|names| table_to_arrow_batch(names.to_table()))
                .transpose()
        }
    }

    /// A source text of the map: the Python str itself, shared without a copy,
    /// or the text of the file Rust read.
    enum MapText {
        Python(PyBackedStr),
        File(String),
    }

    impl AsRef<str> for MapText {
        fn as_ref(&self) -> &str {
            match self {
                MapText::Python(text) => text,
                MapText::File(text) => text,
            }
        }
    }

    type Mapper = crate::source_map::SourceMapper<MapText>;

    /// Blocks per chunk of a streamed batch: small, so the chunks mapped
    /// ahead in parallel hold little memory.
    const STREAM_CHUNK_BLOCKS: usize = 8192;

    /// The validity of a column, `None` when no entry is null.
    fn nulls(valid: crate::source_map::Bitmap) -> Option<arrow_buffer::NullBuffer> {
        use arrow_buffer::{BooleanBuffer, Buffer, NullBuffer};
        (valid.nulls > 0).then(|| NullBuffer::new(BooleanBuffer::new(Buffer::from_vec(valid.bytes), 0, valid.len)))
    }

    fn arrow_error(error: arrow_schema::ArrowError) -> PyErr {
        PyErr::new::<PyValueError, _>(format!("Arrow array build failed: {error}"))
    }

    fn u32_column(values: Vec<u32>, valid: Option<crate::source_map::Bitmap>) -> arrow_array::ArrayRef {
        Arc::new(arrow_array::UInt32Array::new(values.into(), valid.and_then(nulls)))
    }

    fn u64_column(values: Vec<u64>, valid: Option<arrow_buffer::NullBuffer>) -> arrow_array::ArrayRef {
        Arc::new(arrow_array::UInt64Array::new(values.into(), valid))
    }

    fn u8_column(values: Vec<u8>) -> arrow_array::ArrayRef {
        Arc::new(arrow_array::UInt8Array::new(values.into(), None))
    }

    fn text_column(
        texts: crate::source_map::Texts,
        valid: Option<crate::source_map::Bitmap>,
    ) -> PyResult<arrow_array::LargeStringArray> {
        use arrow_buffer::{Buffer, OffsetBuffer};
        let offsets = OffsetBuffer::new(texts.offsets.into());
        arrow_array::LargeStringArray::try_new(offsets, Buffer::from_vec(texts.bytes), valid.and_then(nulls))
            .map_err(arrow_error)
    }

    fn dictionary_column(
        keys: Vec<u32>,
        valid: Option<crate::source_map::Bitmap>,
        values: arrow_array::ArrayRef,
    ) -> PyResult<arrow_array::ArrayRef> {
        let keys = arrow_array::UInt32Array::new(keys.into(), valid.and_then(nulls));
        let column = arrow_array::DictionaryArray::try_new(keys, values).map_err(arrow_error)?;
        Ok(Arc::new(column))
    }

    /// The two start and end columns of a nullable range.
    fn range_columns(ranges: crate::source_map::Ranges) -> (arrow_array::ArrayRef, arrow_array::ArrayRef) {
        let valid = nulls(ranges.valid);
        (u64_column(ranges.start, valid.clone()), u64_column(ranges.end, valid))
    }

    /// One table as an [`ArrowBatch`]: each `(name, array)` a nullable column.
    fn arrow_table(columns: Vec<(&str, arrow_array::ArrayRef)>) -> PyResult<ArrowBatch> {
        use arrow_array::{Array, RecordBatch, StructArray};
        use arrow_schema::{Field, Schema};
        let fields: Vec<Field> = columns
            .iter()
            .map(|(name, array)| Field::new(*name, array.data_type().clone(), true))
            .collect();
        let arrays = columns.into_iter().map(|(_, array)| array).collect();
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).map_err(arrow_error)?;
        Ok(ArrowBatch {
            data: StructArray::from(batch).into_data(),
        })
    }

    /// A chunk as its `(blocks, words)` Arrow tables. The chunk's buffers
    /// become the Arrow buffers; nothing is copied.
    fn chunk_tables(
        chunk: crate::source_map::Chunk,
        sources: &arrow_array::ArrayRef,
    ) -> PyResult<(ArrowBatch, ArrowBatch)> {
        use arrow_array::ArrayRef;
        let (b, w) = (chunk.blocks, chunk.words);
        let blocks = arrow_table(vec![
            ("block_id", u32_column(b.block_id, None)),
            ("source", dictionary_column(b.source, None, sources.clone())?),
            ("line", u32_column(b.line, None)),
            ("start", u64_column(b.start, None)),
            ("end", u64_column(b.end, None)),
            ("next", u64_column(b.next, None)),
            ("kind", u8_column(b.kind)),
            (
                "diagnostic",
                Arc::new(text_column(b.diagnostic.texts, Some(b.diagnostic.valid))?) as ArrayRef,
            ),
        ])?;
        let address_values: ArrayRef = Arc::new(text_column(w.address.values, None)?);
        let group_values: ArrayRef = Arc::new(text_column(w.group.values, None)?);
        let (name_start, name_end) = range_columns(w.name);
        let (index_start, index_end) = range_columns(w.index);
        let (value_start, value_end) = range_columns(w.value);
        let words = arrow_table(vec![
            ("block_id", u32_column(w.block_id, None)),
            ("word", u32_column(w.word, None)),
            ("parent", u32_column(w.parent, Some(w.parent_valid))),
            ("kind", u8_column(w.kind)),
            (
                "address",
                dictionary_column(w.address.keys, Some(w.address.valid), address_values)?,
            ),
            (
                "group",
                dictionary_column(w.group.keys, Some(w.group.valid), group_values)?,
            ),
            ("start", u64_column(w.start, None)),
            ("end", u64_column(w.end, None)),
            ("name_start", name_start),
            ("name_end", name_end),
            ("index_start", index_start),
            ("index_end", index_end),
            ("value_start", value_start),
            ("value_end", value_end),
        ])?;
        Ok((blocks, words))
    }

    /// The sources of a map (#163), scanned and ready to be mapped. The
    /// tables are built when asked for, so a caller that streams the map
    /// never holds all of it.
    #[pyclass(frozen)]
    struct SourceMapSource {
        mapper: Arc<Mapper>,
        /// The dictionary values of the `source` column.
        sources: arrow_array::ArrayRef,
    }

    #[pymethods]
    impl SourceMapSource {
        /// The source names in id order: `""`, then the subprogram names as passed.
        fn source_names(&self) -> Vec<String> {
            self.mapper.source_names().to_vec()
        }

        /// The byte length of each source, in id order.
        fn source_lengths(&self) -> Vec<usize> {
            self.mapper.source_lengths()
        }

        /// The number of mapped blocks of each source, in id order.
        fn block_counts(&self) -> Vec<usize> {
            self.mapper.block_counts()
        }

        /// The whole map as a list of `(blocks, words)` chunks in block order,
        /// never empty.
        fn tables(&self, py: Python<'_>) -> PyResult<Vec<(ArrowBatch, ArrowBatch)>> {
            let mapper = self.mapper.clone();
            let mut chunks = py.detach(move || mapper.map_all(crate::source_map::MAP_CHUNK_BLOCKS));
            if chunks.is_empty() {
                chunks.push(crate::source_map::Chunk::default());
            }
            chunks
                .into_iter()
                .map(|chunk| chunk_tables(chunk, &self.sources))
                .collect()
        }

        /// An iterator of batches of `batch_size` blocks, each a list of
        /// `(blocks, words)` chunks.
        fn batches(&self, batch_size: usize) -> SourceMapBatches {
            SourceMapBatches {
                mapper: self.mapper.clone(),
                sources: self.sources.clone(),
                plan: crate::source_map::PlanCursor::new(batch_size, STREAM_CHUNK_BLOCKS),
                mapped: std::collections::VecDeque::new(),
            }
        }
    }

    /// The batches of a source map, mapped as they are asked for. One caller
    /// at a time: `__next__` borrows the iterator mutably, so a second thread
    /// that calls it meanwhile gets a RuntimeError, like the other iterators.
    #[pyclass]
    struct SourceMapBatches {
        mapper: Arc<Mapper>,
        sources: arrow_array::ArrayRef,
        /// Where the chunks not mapped yet start.
        plan: crate::source_map::PlanCursor,
        /// Chunks mapped ahead, each with whether it ends its batch.
        mapped: std::collections::VecDeque<(crate::source_map::Chunk, bool)>,
    }

    #[pymethods]
    impl SourceMapBatches {
        fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
            slf
        }

        fn __next__(&mut self, py: Python<'_>) -> PyResult<Option<Vec<(ArrowBatch, ArrowBatch)>>> {
            use rayon::prelude::*;
            let mut batch = Vec::new();
            loop {
                if self.mapped.is_empty() {
                    // One chunk per thread at a time bounds what is mapped ahead.
                    let ahead = rayon::current_num_threads().max(1);
                    let mapper = self.mapper.clone();
                    let specs: Vec<_> = (0..ahead).map_while(|_| self.plan.next_spec(&mapper)).collect();
                    if specs.is_empty() {
                        break;
                    }
                    // No lock is held here: the mutable borrow keeps other callers out.
                    let chunks: Vec<_> = py.detach(move || {
                        specs
                            .par_iter()
                            .map(|spec| (mapper.map_chunk(spec), spec.ends_batch))
                            .collect()
                    });
                    self.mapped.extend(chunks);
                }
                let (chunk, ends_batch) = self.mapped.pop_front().expect("chunks were just mapped");
                batch.push(chunk_tables(chunk, &self.sources)?);
                if ends_batch {
                    break;
                }
            }
            Ok((!batch.is_empty()).then_some(batch))
        }
    }

    /// The variable names a provider declares that it serves, for the run and the map.
    fn provider_names(provider: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        provider.getattr("names")?.extract()
    }

    /// Scan a program and its subprograms for the source map (#163). See
    /// `nc_source_map` in the Python package.
    #[pyfunction]
    #[pyo3(signature = (input, subprograms = None, lines = None, input_is_path = false, required_subprograms = None, m_function_subprograms = None, external_variables = None))]
    #[allow(clippy::too_many_arguments)]
    fn nc_source_map(
        input: PyBackedStr,
        subprograms: Option<HashMap<String, PyBackedStr>>,
        lines: Option<(usize, usize)>,
        input_is_path: bool,
        required_subprograms: Option<Vec<String>>,
        m_function_subprograms: Option<HashMap<u32, String>>,
        external_variables: Option<Py<PyAny>>,
        py: Python<'_>,
    ) -> PyResult<SourceMapSource> {
        let external_variables = match external_variables.as_ref().map(|served| served.bind(py)) {
            None => Vec::new(),
            Some(provider) if provider.hasattr("names")? => provider_names(provider)?,
            Some(name) if name.is_instance_of::<pyo3::types::PyString>() => {
                return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "external_variables must be a list of names, not a single string",
                ));
            }
            Some(names) => match names.try_iter() {
                Ok(names) => names.map(|name| name?.extract::<String>()).collect::<PyResult<_>>()?,
                // Neither names nor a provider: the error the run gives for it.
                Err(_) => provider_names(names)?,
            },
        };
        let main = if input_is_path {
            let text = std::fs::read_to_string(&*input)
                .map_err(|e| PyErr::new::<PyValueError, _>(format!("Error reading input file '{}': {}", input, e)))?;
            MapText::File(text)
        } else {
            MapText::Python(input)
        };
        let subprograms: Vec<(String, MapText)> = subprograms
            .unwrap_or_default()
            .into_iter()
            .map(|(name, text)| (name, MapText::Python(text)))
            .collect();
        let names = crate::source_map::RunNames {
            required_subprograms: required_subprograms.unwrap_or_default(),
            m_function_subprograms: m_function_subprograms.unwrap_or_default(),
            external_variables,
        };
        let mapper = py
            .detach(move || Mapper::new(main, subprograms, lines)?.with_names(names))
            .map_err(|error| PyErr::new::<PyValueError, _>(error.to_string()))?;
        let names = crate::source_map::Texts::from_iter(mapper.source_names().iter().map(String::as_str));
        Ok(SourceMapSource {
            sources: Arc::new(text_column(names, None)?),
            mapper: Arc::new(mapper),
        })
    }

    /// Interpret an NC program lazily into columnar batches: returns an iterator
    /// of Arrow record batches (transferred zero-copy via `pyo3-arrow`), each
    /// covering up to `batch_size` output rows and built column-wise on a worker
    /// thread. Wrapping each with `pl.DataFrame` and concatenating reconstructs
    /// `nc_to_dataframe`.
    #[pyfunction]
    #[pyo3(signature = (input, batch_size = 500_000, definitions = None, variables = None, start = None, axis_identifiers = None, extra_axes = None, iteration_limit = 10000, disable_forward_fill = false, axis_index_map = None, allow_undefined_variables = false, input_is_path = false, flatten_tolerance = None, include_line_numbers = false, include_variables = false, subprograms = None, external_variables = None, m_function_subprograms = None, required_subprograms = None, stop_on_setal = false, defer_rows = false, include_frame = false, work_offsets = None, include_frame_events = false, include_undeclared_names = false, allow_undeclared_assignments = true, comment_rows = true, include_block_ids = false))]
    #[allow(clippy::too_many_arguments)]
    fn nc_to_batches(
        input: PyBackedStr,
        batch_size: usize,
        definitions: Option<Vec<String>>,
        variables: Option<Bound<'_, PyDict>>,
        start: Option<Bound<'_, PyDict>>,
        axis_identifiers: Option<Vec<String>>,
        extra_axes: Option<Vec<String>>,
        iteration_limit: usize,
        disable_forward_fill: bool,
        axis_index_map: Option<HashMap<String, usize>>,
        allow_undefined_variables: bool,
        input_is_path: bool,
        flatten_tolerance: Option<f64>,
        include_line_numbers: bool,
        include_variables: bool,
        subprograms: Option<HashMap<String, String>>,
        external_variables: Option<Py<PyAny>>,
        m_function_subprograms: Option<HashMap<u32, String>>,
        required_subprograms: Option<Vec<String>>,
        stop_on_setal: bool,
        defer_rows: bool,
        include_frame: bool,
        work_offsets: Option<HashMap<String, [f64; 6]>>,
        include_frame_events: bool,
        include_undeclared_names: bool,
        allow_undeclared_assignments: bool,
        comment_rows: bool,
        include_block_ids: bool,
        py: Python<'_>,
    ) -> PyResult<NcBatchIterator> {
        // The provider declares the variable names it serves.
        let external_names = external_variables
            .as_ref()
            .map(|provider| provider_names(provider.bind(py)))
            .transpose()?;
        if batch_size == 0 {
            return Err(PyErr::new::<PyValueError, _>("batch_size must be greater than 0"));
        }
        // Read the program here when given a path (see nc_to_rows).
        let input = source_text(input, input_is_path)?;
        let inputs = start_inputs(definitions, variables.as_ref(), start.as_ref())?;
        let options = run_options(
            py,
            axis_identifiers,
            extra_axes,
            iteration_limit,
            axis_index_map,
            allow_undefined_variables,
        )?;
        let (batch_receiver, events_receiver, run) = batch_stream(
            py,
            input,
            batch_size,
            inputs,
            options,
            disable_forward_fill,
            flatten_tolerance,
            include_line_numbers,
            include_variables,
            subprograms.unwrap_or_default(),
            external_names,
            m_function_subprograms.unwrap_or_default(),
            required_subprograms.unwrap_or_default(),
            stop_on_setal,
            defer_rows,
            include_frame,
            work_offsets,
            include_frame_events,
            include_undeclared_names,
            allow_undeclared_assignments,
            comment_rows,
            include_block_ids,
        )?;

        // Only hold the events receiver when recording; otherwise leave it
        // `None` so `.variable_events` stays `None`.
        let events = include_variables.then_some(events_receiver);
        NcBatchIterator::new(batch_receiver, external_variables, events, run)
    }

    /// Test entry point, private to the package's own tests: a real row or
    /// batch iterator whose run interprets `program` and then fails to end
    /// with a result. `end` is "panic_str", "panic_string", "panic_other" or
    /// "no_result". It needs an explicit call, so no setting of the process
    /// can make a normal run fail.
    #[pyfunction]
    fn _test_stream_failure(py: Python<'_>, stream: &str, program: String, end: &str) -> PyResult<Py<PyAny>> {
        let fail: fn(bool) -> Result<FinalState, ParsingError> = match end {
            "panic_str" => |_| panic!("test panic with a str payload"),
            "panic_string" => |completed| panic!("test panic after the rows, run completed: {completed}"),
            "panic_other" => |_| std::panic::panic_any(42_u8),
            "no_result" => |_| Err(ParsingError::StreamClosed),
            _ => return Err(PyValueError::new_err(format!("unknown end {end:?}"))),
        };
        let failing = |run: Run| -> Run { Box::new(move || fail(run().is_ok())) };
        let input = SourceText::from(program);
        let inputs = start_inputs(None, None, None)?;
        let options = run_options(py, None, None, 10_000, None, false)?;
        match stream {
            "rows" => {
                let (rows, run) = row_stream(input, inputs, options, None, true);
                Ok(Py::new(py, NcRowIterator::new(rows, failing(run), true, false)?)?.into_any())
            }
            "batches" => {
                let (batches, _events, run) = batch_stream(
                    py,
                    input,
                    1,
                    inputs,
                    options,
                    false,
                    None,
                    false,
                    false,
                    HashMap::new(),
                    None,
                    HashMap::new(),
                    Vec::new(),
                    false,
                    false,
                    false,
                    None,
                    false,
                    false,
                    true,
                    true,
                    false,
                )?;
                Ok(Py::new(py, NcBatchIterator::new(batches, None, None, failing(run))?)?.into_any())
            }
            _ => Err(PyValueError::new_err(format!("unknown stream {stream:?}"))),
        }
    }

    /// Define the Python module
    #[pymodule(name = "_internal")]
    pub fn nc_gcode_interpreter(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(nc_to_rows, m)?)?;
        m.add_function(wrap_pyfunction!(nc_to_batches, m)?)?;
        m.add_function(wrap_pyfunction!(_test_stream_failure, m)?)?;
        m.add_class::<NcRowIterator>()?;
        m.add_class::<NcBatchIterator>()?;
        m.add_function(wrap_pyfunction!(nc_source_map, m)?)?;
        m.add_class::<SourceMapSource>()?;
        m.add_class::<SourceMapBatches>()?;
        let block_kinds: Vec<&str> = crate::source_map::BlockKind::ALL
            .iter()
            .map(|kind| kind.name())
            .collect();
        m.add("SOURCE_MAP_BLOCK_KINDS", block_kinds)?;
        let word_kinds: Vec<&str> = crate::source_map::WordKind::ALL
            .iter()
            .map(|kind| kind.name())
            .collect();
        m.add("SOURCE_MAP_WORD_KINDS", word_kinds)?;
        m.add("NcError", m.py().get_type::<NcError>())?;
        // The Python layer orders and lists the per-axis settings from the table, not by hand.
        m.add("AXIS_SETTING_COMMANDS", crate::axis_settings::commands())?;
        m.add(
            "AXIS_SETTING_STATE_KEYS",
            AxisSetting::ALL.map(|setting| setting.spec().state_key).to_vec(),
        )?;
        Ok(())
    }
}

#[cfg(feature = "python")]
pub use python_bindings::nc_gcode_interpreter;

#[cfg(test)]
mod tests {
    /// The Arrow handoff stores G-group codes as u8, and the encoding must agree with classification.
    #[test]
    fn g_group_vocabularies_fit_u8_and_match_classification() {
        for group in crate::modal_groups::MODAL_G_GROUPS
            .iter()
            .chain(crate::modal_groups::NON_MODAL_G_GROUPS.iter())
        {
            let values = crate::modal_groups::g_group_values(group).expect("every G group has a vocabulary");
            assert!(
                !values.is_empty() && values.len() <= 256,
                "{group}: {} commands",
                values.len()
            );
            for value in values {
                assert_eq!(
                    crate::modal_groups::classify_g_command(value).map(|(g, _)| g),
                    Some(*group)
                );
            }
        }
        assert_eq!(crate::modal_groups::g_group_values("T"), None);
    }
}
