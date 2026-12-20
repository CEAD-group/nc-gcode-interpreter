//! The thread a streaming run interprets on, and how it ends: with a result,
//! with the run's own error, or as a failure the consumer is told about. A
//! worker that panics or ends with nothing never looks like a finished run
//! (#170).

use std::any::Any;
use std::sync::{mpsc, Mutex};
use std::thread::JoinHandle;

/// The text of a panic payload: `panic!` carries a `&str` or a `String`,
/// `panic_any` anything else.
pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        message.to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "a panic payload that is not a string".to_string()
    }
}

/// Why a worker has no result for its consumer.
#[derive(Debug, PartialEq)]
pub(crate) enum WorkerFailure<E> {
    /// The run reported its own error.
    Error(E),
    /// The thread panicked, with this message.
    Panicked(String),
    /// The thread ended without a result, an error or a panic.
    NoResult,
}

/// A thread that runs one closure and hands its result to [`Worker::finish`].
pub(crate) struct Worker<T, E> {
    // In a Mutex because a pyclass field must be Sync.
    result: Mutex<mpsc::Receiver<Result<T, E>>>,
    handle: JoinHandle<()>,
}

impl<T: Send + 'static, E: Send + 'static> Worker<T, E> {
    /// Run `run` on a new thread. It returns `None` only when its consumer
    /// hung up, so that nobody is left to read a result.
    pub(crate) fn spawn(
        name: &str,
        run: impl FnOnce() -> Option<Result<T, E>> + Send + 'static,
    ) -> std::io::Result<Self> {
        let (sender, receiver) = mpsc::sync_channel(1);
        let handle = std::thread::Builder::new().name(name.to_string()).spawn(move || {
            if let Some(result) = run() {
                let _ = sender.send(result);
            }
        })?;
        Ok(Worker {
            result: Mutex::new(receiver),
            handle,
        })
    }

    /// Wait for the thread to end. The consumer calls this once the worker's
    /// output is exhausted, so anything but a result is a failure.
    pub(crate) fn finish(self) -> Result<T, WorkerFailure<E>> {
        let received = self.result.into_inner().expect("result receiver mutex poisoned").recv();
        let joined = self.handle.join();
        match (received, joined) {
            // The run's own error explains the run; a panic cannot follow it.
            (Ok(Err(error)), _) => Err(WorkerFailure::Error(error)),
            (_, Err(payload)) => Err(WorkerFailure::Panicked(panic_message(payload.as_ref()))),
            (Ok(Ok(value)), Ok(())) => Ok(value),
            (Err(_), Ok(())) => Err(WorkerFailure::NoResult),
        }
    }

    /// Wait for the thread to end when another error has already ended the run.
    pub(crate) fn abandon(self) {
        drop(self.result);
        let _ = self.handle.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caught(panic: impl FnOnce() + std::panic::UnwindSafe) -> Box<dyn Any + Send> {
        std::panic::catch_unwind(panic).expect_err("the closure panics")
    }

    #[test]
    fn panic_message_reads_str_and_string_payloads() {
        assert_eq!(panic_message(caught(|| panic!("a literal")).as_ref()), "a literal");
        let line = 7;
        assert_eq!(panic_message(caught(|| panic!("line {line}")).as_ref()), "line 7");
        assert_eq!(
            panic_message(caught(|| std::panic::panic_any("owned".to_string())).as_ref()),
            "owned"
        );
    }

    #[test]
    fn panic_message_names_a_payload_that_is_not_a_string() {
        assert_eq!(
            panic_message(caught(|| std::panic::panic_any(42_u8)).as_ref()),
            "a panic payload that is not a string"
        );
    }

    fn spawn(run: impl FnOnce() -> Option<Result<u8, String>> + Send + 'static) -> Worker<u8, String> {
        Worker::spawn("worker-test", run).expect("spawn")
    }

    #[test]
    fn a_worker_ends_with_its_result_or_its_error() {
        assert_eq!(spawn(|| Some(Ok(3))).finish(), Ok(3));
        assert_eq!(
            spawn(|| Some(Err("bad".to_string()))).finish(),
            Err(WorkerFailure::Error("bad".to_string()))
        );
    }

    #[test]
    fn a_panic_is_a_failure_with_its_message() {
        assert_eq!(
            spawn(|| panic!("boom {}", 1)).finish(),
            Err(WorkerFailure::Panicked("boom 1".to_string()))
        );
    }

    #[test]
    fn a_panic_after_output_is_still_a_failure() {
        let (sender, receiver) = mpsc::sync_channel(4);
        let worker = spawn(move || {
            for row in 0..3 {
                sender.send(row).expect("the consumer reads");
            }
            panic!("after three rows")
        });
        assert_eq!(receiver.iter().collect::<Vec<_>>(), [0, 1, 2]);
        assert_eq!(
            worker.finish(),
            Err(WorkerFailure::Panicked("after three rows".to_string()))
        );
    }

    #[test]
    fn ending_without_a_result_is_a_failure() {
        assert_eq!(spawn(|| None).finish(), Err(WorkerFailure::NoResult));
    }

    #[test]
    fn abandon_waits_for_the_thread() {
        let (sender, receiver) = mpsc::channel();
        spawn(move || {
            sender.send(()).expect("the test reads");
            None
        })
        .abandon();
        assert_eq!(receiver.try_recv(), Ok(()));
    }
}
