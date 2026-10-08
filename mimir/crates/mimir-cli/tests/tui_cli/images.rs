use super::{CTRL_C, ProcessSandbox, PtyProcess, provider::ProviderServer};
use base64::Engine as _;
use serde_json::json;
use std::fs;

#[test]
fn slash_plugin_submit_forwards_pasted_image_to_real_provider() {
    slash_image_workflow(false);
}

#[test]
fn typed_slash_plugin_submit_forwards_pasted_image_to_real_provider() {
    slash_image_workflow(true);
}

fn slash_image_workflow(typed: bool) {
    let provider = ProviderServer::start();
    let sandbox = ProcessSandbox::offline(provider.base_url());
    let models_path = sandbox.agent_dir().join("models.json");
    let mut models: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&models_path).unwrap()).unwrap();
    models["providers"]["process-test"]["models"]["offline"]["input"] = json!(["text", "image"]);
    fs::write(models_path, models.to_string()).unwrap();
    let (command, expected_text) = if let Ok(package) = std::env::var("MIMIR_IMAGE_PLUGIN_PACKAGE")
    {
        let installed = sandbox.run(&["plugin", "install", &package], None);
        assert!(
            installed.status.success(),
            "{}",
            String::from_utf8_lossy(&installed.stderr)
        );
        ("/regression-first", "inspect")
    } else {
        let package = sandbox.agent_dir().join("plugins/example.images");
        fs::create_dir_all(&package).unwrap();
        fs::write(package.join("mimir-plugin.toml"), "manifest_version = 1\nid = \"example.images\"\nversion = \"0.0.0\"\nartifact = \"plugin.wasm\"\n").unwrap();
        fs::write(
            package.join("plugin.wasm"),
            mimir_test_support::guest("human_command"),
        )
        .unwrap();
        ("/ask", "prompt:inspect")
    };
    let image_path = sandbox.project().join("sample.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]))
        .save(&image_path)
        .unwrap();
    let cols = std::env::var("MIMIR_IMAGE_COLUMNS")
        .map_or(100, |value| value.parse().expect("terminal width"));
    let mut tui = PtyProcess::spawn(&sandbox, &[], 30, cols);
    tui.wait_for_screen("Shift+Tab: mode");
    if typed {
        for character in format!("{command} inspect ").bytes() {
            tui.send(&[character]);
        }
    } else {
        tui.send(format!("\x1b[200~{command} inspect \x1b[201~").as_bytes());
    }
    tui.wait_for_screen(&format!("{command} inspect"));
    tui.send(format!("\x1b[200~{}\x1b[201~", image_path.display()).as_bytes());
    if cols >= 60 {
        tui.wait_for_screen(&format!("{command} inspect [Image #1]"));
    } else {
        tui.wait_for_screen(command);
        tui.wait_for_screen("inspect");
        tui.wait_for_screen("[Image");
        tui.wait_for_screen("#1]");
    }
    println!("=== slash image draft ===\n{}", tui.screen());
    tui.send(b"\r");
    let request = provider.request_showing(|| tui.screen());
    let user = request.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|message| message["role"] == "user")
        .unwrap();
    let blocks = user["content"].as_array().unwrap();
    assert!(
        blocks.iter().any(|block| block["type"] == "text"
            && block["text"].as_str().unwrap().contains(expected_text))
    );
    let images = blocks
        .iter()
        .filter(|block| block["type"] == "image_url")
        .collect::<Vec<_>>();
    assert_eq!(
        images.len(),
        1,
        "provider must receive the plugin workflow image"
    );
    let url = images[0]["image_url"]["url"].as_str().unwrap();
    let encoded = url.strip_prefix("data:image/png;base64,").unwrap();
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .unwrap();
    assert_eq!(
        image::load_from_memory(&decoded).unwrap().to_rgba8(),
        image::RgbaImage::from_pixel(2, 2, image::Rgba([255, 0, 0, 255]))
    );
    request.text("image workflow completed");
    tui.wait_for_screen("image workflow completed");
    tui.wait_for_screen("Shift+Tab: mode");
    println!("=== slash image completion ===\n{}", tui.screen());
    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("cleanup timed out"), "{output}");
    provider.assert_no_request();
}
