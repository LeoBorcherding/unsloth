//! Process host interface.

use super::{
    Command, Duration, ExitStatus, GuestStore, MAX_OWNED_PROCESSES, OwnedProcess,
    PROCESS_IO_CHUNK_BYTES, ProcessPipe, Resource, Stdio, TrySendError, component, host_process,
    process_input,
};

impl wasmtime_wasi::WasiView for GuestStore {
    fn ctx(&mut self) -> wasmtime_wasi::WasiCtxView<'_> {
        wasmtime_wasi::WasiView::ctx(&mut self.host_system)
    }
}

impl wasmtime_wasi::p2::bindings::sync::io::poll::Host for GuestStore {
    fn poll(
        &mut self,
        pollables: Vec<Resource<wasmtime_wasi_io::poll::DynPollable>>,
    ) -> wasmtime::Result<Vec<u32>> {
        if pollables.is_empty() {
            return Err(wasmtime::Error::msg("cannot poll an empty pollable list"));
        }
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(wasmtime::Error::msg(format!(
                    "Host System operation interrupted: {error:?}"
                )));
            }
            let mut ready = Vec::new();
            for (index, pollable) in pollables.iter().enumerate() {
                if <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::ready(
                    self.host_resource_table(),
                    Resource::new_borrow(pollable.rep()),
                )? {
                    ready.push(u32::try_from(index)?);
                }
            }
            if !ready.is_empty() {
                return Ok(ready);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

impl wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable for GuestStore {
    fn ready(
        &mut self,
        pollable: Resource<wasmtime_wasi_io::poll::DynPollable>,
    ) -> wasmtime::Result<bool> {
        if let Some(error) = self.process_interruption() {
            return Err(wasmtime::Error::msg(format!(
                "Host System operation interrupted: {error:?}"
            )));
        }
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::ready(
            self.host_resource_table(),
            pollable,
        )
    }

    fn block(
        &mut self,
        pollable: Resource<wasmtime_wasi_io::poll::DynPollable>,
    ) -> wasmtime::Result<()> {
        loop {
            if self.ready(Resource::new_borrow(pollable.rep()))? {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn drop(
        &mut self,
        pollable: Resource<wasmtime_wasi_io::poll::DynPollable>,
    ) -> wasmtime::Result<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::drop(
            self.host_resource_table(),
            pollable,
        )
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "this boundary consumes an owned request or service snapshot even when the current implementation only inspects or clones its contents"
)]
fn interrupted_stream_error(
    error: host_process::ProcessError,
) -> wasmtime_wasi_io::streams::StreamError {
    wasmtime_wasi_io::streams::StreamError::trap(&format!(
        "Host System operation interrupted: {error:?}"
    ))
}

impl wasmtime_wasi::p2::bindings::sync::io::streams::Host for GuestStore {
    fn convert_stream_error(
        &mut self,
        error: wasmtime_wasi_io::streams::StreamError,
    ) -> wasmtime::Result<wasmtime_wasi::p2::bindings::sync::io::streams::StreamError> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::Host>::convert_stream_error(
            self.host_resource_table(),
            error,
        )
    }
}

impl wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream for GuestStore {
    fn read(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<Vec<u8>> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream>::read(
            self.host_resource_table(), stream, len,
        )
    }

    fn blocking_read(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<Vec<u8>> {
        if len == 0 {
            return self.read(stream, len);
        }
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(interrupted_stream_error(error));
            }
            let bytes = self.read(Resource::new_borrow(stream.rep()), len)?;
            if !bytes.is_empty() {
                return Ok(bytes);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn skip(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream>::skip(
            self.host_resource_table(), stream, len,
        )
    }

    fn blocking_skip(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        if len == 0 {
            return self.skip(stream, len);
        }
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(interrupted_stream_error(error));
            }
            let skipped = self.skip(Resource::new_borrow(stream.rep()), len)?;
            if skipped != 0 {
                return Ok(skipped);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn subscribe(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
    ) -> wasmtime::Result<Resource<wasmtime_wasi_io::poll::DynPollable>> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream>::subscribe(
            self.host_resource_table(), stream,
        )
    }

    fn drop(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynInputStream>,
    ) -> wasmtime::Result<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostInputStream>::drop(
            self.host_resource_table(), stream,
        )
    }
}

impl wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream for GuestStore {
    fn check_write(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::check_write(
            self.host_resource_table(), stream,
        )
    }

    fn write(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        contents: Vec<u8>,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::write(
            self.host_resource_table(), stream, contents,
        )
    }

    fn blocking_write_and_flush(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        contents: Vec<u8>,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        if contents.len() > 4096 {
            return Err(wasmtime_wasi_io::streams::StreamError::trap(
                "Buffer too large for blocking-write-and-flush (expected at most 4096)",
            ));
        }
        let mut offset = 0;
        while offset < contents.len() {
            if let Some(error) = self.process_interruption() {
                return Err(interrupted_stream_error(error));
            }
            let permit = usize::try_from(self.check_write(Resource::new_borrow(stream.rep()))?)
                .unwrap_or(usize::MAX);
            if permit == 0 {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
            let end = contents.len().min(offset.saturating_add(permit));
            self.write(
                Resource::new_borrow(stream.rep()),
                contents[offset..end].to_vec(),
            )?;
            offset = end;
        }
        self.blocking_flush(stream)
    }

    fn flush(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::flush(
            self.host_resource_table(), stream,
        )
    }

    fn blocking_flush(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        self.flush(Resource::new_borrow(stream.rep()))?;
        let pollable = self
            .subscribe(Resource::new_borrow(stream.rep()))
            .map_err(wasmtime_wasi_io::streams::StreamError::Trap)?;
        let wait = <Self as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::block(
            self,
            Resource::new_borrow(pollable.rep()),
        )
        .map_err(wasmtime_wasi_io::streams::StreamError::Trap);
        let drop = <Self as wasmtime_wasi::p2::bindings::sync::io::poll::HostPollable>::drop(
            self, pollable,
        )
        .map_err(wasmtime_wasi_io::streams::StreamError::Trap);
        wait?;
        drop
    }

    fn subscribe(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime::Result<Resource<wasmtime_wasi_io::poll::DynPollable>> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::subscribe(
            self.host_resource_table(), stream,
        )
    }

    fn write_zeroes(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::write_zeroes(
            self.host_resource_table(), stream, len,
        )
    }

    fn blocking_write_zeroes_and_flush(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<()> {
        if len > 4096 {
            return Err(wasmtime_wasi_io::streams::StreamError::trap(
                "Buffer too large for blocking-write-zeroes-and-flush (expected at most 4096)",
            ));
        }
        self.blocking_write_and_flush(
            stream,
            vec![0; usize::try_from(len).expect("value is within the supported range")],
        )
    }

    fn splice(
        &mut self,
        destination: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        source: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::splice(
            self.host_resource_table(), destination, source, len,
        )
    }

    fn blocking_splice(
        &mut self,
        destination: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
        source: Resource<wasmtime_wasi_io::streams::DynInputStream>,
        len: u64,
    ) -> wasmtime_wasi_io::streams::StreamResult<u64> {
        if len == 0 {
            return Ok(0);
        }
        loop {
            if let Some(error) = self.process_interruption() {
                return Err(interrupted_stream_error(error));
            }
            let transferred = self.splice(
                Resource::new_borrow(destination.rep()),
                Resource::new_borrow(source.rep()),
                len,
            )?;
            if transferred != 0 {
                return Ok(transferred);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn drop(
        &mut self,
        stream: Resource<wasmtime_wasi_io::streams::DynOutputStream>,
    ) -> wasmtime::Result<()> {
        <component::ResourceTable as wasmtime_wasi::p2::bindings::sync::io::streams::HostOutputStream>::drop(
            self.host_resource_table(), stream,
        )
    }
}

impl wasmtime_wasi_http::WasiHttpView for GuestStore {
    fn http(&mut self) -> wasmtime_wasi_http::WasiHttpCtxView<'_> {
        wasmtime_wasi_http::WasiHttpView::http(&mut self.host_system)
    }
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn process_error(error: impl ToString) -> host_process::ProcessError {
    host_process::ProcessError::Failed(error.to_string())
}

fn process_status(status: ExitStatus) -> host_process::ExitStatus {
    host_process::ExitStatus {
        success: status.success(),
        code: status.code(),
    }
}

impl host_process::Host for GuestStore {
    fn start(
        &mut self,
        options: host_process::StartOptions,
    ) -> Result<Resource<host_process::Child>, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        if self.processes.len() >= MAX_OWNED_PROCESSES {
            return Err(host_process::ProcessError::LimitExhausted);
        }

        let rep = self.next_process_rep;
        self.next_process_rep = self
            .next_process_rep
            .checked_add(1)
            .ok_or(host_process::ProcessError::LimitExhausted)?;
        let mut command = Command::new(options.program);
        command
            .args(options.arguments)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        command.current_dir(
            options
                .working_directory
                .as_deref()
                .map_or_else(|| self.host_system.workspace(), std::path::Path::new),
        );
        command.envs(
            options
                .environment
                .into_iter()
                .map(|variable| (variable.name, variable.value)),
        );
        let mut child = command.spawn().map_err(process_error)?;
        #[cfg(unix)]
        let process_group = nix::unistd::Pid::from_raw(
            i32::try_from(child.id()).map_err(|_| process_error("process id overflow"))?,
        );
        let (stdin, stdin_worker) = child
            .stdin
            .take()
            .map(process_input)
            .ok_or_else(|| process_error("process stdin unavailable"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| process_error("process stdout unavailable"))?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| process_error("process stderr unavailable"))?;
        self.processes.insert(
            rep,
            OwnedProcess {
                child,
                stdin: Some(stdin),
                stdin_worker: Some(stdin_worker),
                stdout: ProcessPipe::new(stdout),
                stderr: ProcessPipe::new(stderr),
                terminal: None,
                #[cfg(unix)]
                process_group: Some(process_group),
            },
        );
        Ok(Resource::new_own(rep))
    }
}

impl host_process::HostChild for GuestStore {
    fn write_stdin(
        &mut self,
        child: Resource<host_process::Child>,
        bytes: Vec<u8>,
    ) -> Result<u64, host_process::ProcessError> {
        let byte_count = bytes.len() as u64;
        // The guest submits one logical frame. Queue bounds and admission belong
        // to the host, not to author retry loops that can leave half a frame sent.
        let mut chunks = bytes.chunks(PROCESS_IO_CHUNK_BYTES);
        let mut pending = chunks.next().map(<[u8]>::to_vec);
        loop {
            if let Some(error) = self.process_interruption() {
                self.processes
                    .get_mut(&child.rep())
                    .ok_or_else(|| process_error("unknown process resource"))?
                    .cancel()
                    .map_err(process_error)?;
                return Err(error);
            }
            let process = self
                .processes
                .get_mut(&child.rep())
                .ok_or_else(|| process_error("unknown process resource"))?;
            let stdin = process
                .stdin
                .as_ref()
                .ok_or_else(|| process_error("process stdin is closed"))?;
            let Some(chunk) = pending.take() else {
                return Ok(byte_count);
            };
            match stdin.try_send(chunk) {
                Ok(()) => pending = chunks.next().map(<[u8]>::to_vec),
                Err(TrySendError::Full(bytes)) => {
                    pending = Some(bytes);
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(TrySendError::Disconnected(_)) => {
                    process.stdin.take();
                    return Err(process_error("process stdin is closed"));
                }
            }
        }
    }

    fn close_stdin(
        &mut self,
        child: Resource<host_process::Child>,
    ) -> Result<(), host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        process.stdin.take();
        Ok(())
    }

    fn read_stdout(
        &mut self,
        child: Resource<host_process::Child>,
        max_bytes: u64,
    ) -> Result<host_process::StreamRead, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        process.stdout.read(max_bytes)
    }

    fn read_stderr(
        &mut self,
        child: Resource<host_process::Child>,
        max_bytes: u64,
    ) -> Result<host_process::StreamRead, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        process.stderr.read(max_bytes)
    }

    fn try_wait(
        &mut self,
        child: Resource<host_process::Child>,
    ) -> Result<Option<host_process::ExitStatus>, host_process::ProcessError> {
        if let Some(error) = self.process_interruption() {
            return Err(error);
        }
        let process = self
            .processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?;
        process
            .try_wait()
            .map(|status| status.map(process_status))
            .map_err(process_error)
    }

    fn wait(
        &mut self,
        child: Resource<host_process::Child>,
    ) -> Result<host_process::ExitStatus, host_process::ProcessError> {
        loop {
            if let Some(error) = self.process_interruption() {
                let process = self
                    .processes
                    .get_mut(&child.rep())
                    .ok_or_else(|| process_error("unknown process resource"))?;
                process.cancel().map_err(process_error)?;
                return Err(error);
            }
            if let Some(status) = self.try_wait(Resource::new_borrow(child.rep()))? {
                return Ok(status);
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn cancel(
        &mut self,
        child: Resource<host_process::Child>,
    ) -> Result<(), host_process::ProcessError> {
        self.processes
            .get_mut(&child.rep())
            .ok_or_else(|| process_error("unknown process resource"))?
            .cancel()
            .map_err(process_error)
    }

    fn handoff(
        &mut self,
        _child: Resource<host_process::Child>,
    ) -> Result<(), host_process::ProcessError> {
        Err(host_process::ProcessError::HandoffUnsupported(format!(
            "{} frontend has no process ownership transfer; {}",
            self.host_system.frontend.as_str(),
            crate::HOST_SYSTEM_RECOVERY_LIMITATIONS
        )))
    }

    fn drop(&mut self, child: Resource<host_process::Child>) -> wasmtime::Result<()> {
        let mut process = self
            .processes
            .remove(&child.rep())
            .ok_or_else(|| wasmtime::Error::msg("unknown process resource"))?;
        process
            .cancel()
            .map_err(|error| wasmtime::Error::msg(error.to_string()))
    }
}
