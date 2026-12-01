//! What the window is allowed to do, checked at the files that decide it.
//!
//! Tauri denies an IPC call whose permission is not granted, and the denial arrives in the
//! frontend as a rejected promise. Both of those failed silently once: the picker had no
//! capability at all, and the call was made outside a `try`, so "Choose folder" did
//! nothing. These are the assertions that would have failed then.

use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

fn read_json(relative: &str) -> serde_json::Value {
    let path = root().join(relative);
    let text = std::fs::read_to_string(&path).expect("the file exists");
    serde_json::from_str(&text).expect("valid JSON")
}

#[test]
fn given_the_app_window_when_read_then_it_has_a_label_a_capability_can_name() {
    let config = read_json("tauri.conf.json");
    let window = &config["app"]["windows"][0];
    // A capability grants a window by its label, and the default label only applies when
    // none is set. Naming it removes the guesswork.
    assert_eq!(
        window["label"], "main",
        "the main window needs an explicit label"
    );
    assert_eq!(
        window["resizable"], true,
        "the layout needs a resizable window"
    );
}

#[test]
fn given_the_dialog_picker_when_called_then_a_capability_grants_it() {
    let capability = read_json("capabilities/default.json");
    let permissions = capability["permissions"]
        .as_array()
        .expect("permissions is a list")
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    // `open()` from tauri-plugin-dialog is refused without this grant, and the refusal is
    // an unhandled rejection unless the caller catches it.
    assert!(
        permissions.iter().any(|p| p.starts_with("dialog:")),
        "the folder picker is used, so the dialog plugin needs a permission: {permissions:?}"
    );
    assert!(
        permissions.iter().any(|p| p.starts_with("core:")),
        "the app's own commands need the core grant: {permissions:?}"
    );
}

#[test]
fn given_a_capability_when_read_then_it_names_a_window_that_exists() {
    let config = read_json("tauri.conf.json");
    let labels: Vec<&str> = config["app"]["windows"]
        .as_array()
        .expect("windows is a list")
        .iter()
        .filter_map(|window| window["label"].as_str())
        .collect();
    let capability = read_json("capabilities/default.json");
    for window in capability["windows"].as_array().expect("windows is a list") {
        let name = window.as_str().expect("a label");
        assert!(
            labels.contains(&name),
            "capability names window {name:?}, the config has {labels:?}"
        );
    }
}
