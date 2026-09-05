#![allow(
    clippy::same_length_and_capacity,
    reason = "wit-bindgen canonical ABI marshalling intentionally reconstructs buffers with equal length and capacity; invocation attributes cannot scope this generated code"
)]
wit_bindgen::generate!({
    path: "../../../mimir-plugin-sdk/wit",
    world: "host-system-process-test",
});

use mimir::plugin_runtime::process;

struct ProcessGuest;

impl Guest for ProcessGuest {
    fn run() -> String {
        let child = process::start(&process::StartOptions {
            program: "/bin/sh".into(),
            arguments: vec!["-c".into(), "read line; printf 'guest:%s' \"$line\"".into()],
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
                process::StreamRead::Pending => {}
                process::StreamRead::Closed => break,
            }
        }
        let large = process::start(&process::StartOptions {
            program: "/bin/cat".into(),
            arguments: Vec::new(),
            working_directory: None,
            environment: Vec::new(),
        })
        .expect("large-frame process should start");
        let frame: Vec<u8> = (0..256 * 1024)
            .map(|index| u8::try_from(index % 251).expect("frame byte is below 251"))
            .collect();
        assert_eq!(large.write_stdin(&frame).unwrap(), frame.len() as u64);
        large.close_stdin().unwrap();
        assert!(large.wait().unwrap().success);
        let mut received = Vec::new();
        loop {
            match large.read_stdout(64 * 1024).unwrap() {
                process::StreamRead::Data(bytes) => received.extend(bytes),
                process::StreamRead::Pending => {}
                process::StreamRead::Closed => break,
            }
        }
        assert_eq!(
            received, frame,
            "one large public-WIT write preserves the frame"
        );
        String::from_utf8(output).expect("process output should be UTF-8")
    }
}

export!(ProcessGuest);
