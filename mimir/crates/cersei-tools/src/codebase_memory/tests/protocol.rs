use super::super::protocol::parse_last_json_line;

#[test]
fn parses_last_json_line_after_logs() {
    let parsed = parse_last_json_line(
        "level=info msg=mem.init\n{\"project\":\"home-alice-code-cersei\",\"status\":\"ready\"}",
    )
    .expect("json line should parse");

    assert_eq!(parsed["status"], "ready");
}
