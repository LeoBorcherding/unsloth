wit_bindgen::generate!({
    path: "../../wit",
    world: "host-system-process-test",
});

use mimir::plugin_runtime::process;

struct ProcessGuest;

impl Guest for ProcessGuest {
    fn run() -> String {
        let child = process::start(&process::StartOptions {
            program: "/bin/sh".into(),
            arguments: vec![
                "-c".into(),
                "read line; printf 'guest:%s' \"$line\"".into(),
            ],
            working_directory: None,
            environment: Vec::new(),
        })
        .expect("process should start");
        child
            .write_stdin(b"contract\n")
            .expect("stdin should accept input");
        child.close_stdin().expect("stdin should close");
        let status = child.wait().expect("process should exit");
        assert!(status.success);
        let mut output = Vec::new();
        loop {
            match child
                .read_stdout(64 * 1024)
                .expect("stdout should remain readable")
            {
                process::StreamRead::Data(bytes) => output.extend(bytes),
                process::StreamRead::Pending => continue,
                process::StreamRead::Closed => break,
            }
        }
        String::from_utf8(output).expect("process output should be UTF-8")
    }
}

export!(ProcessGuest);
