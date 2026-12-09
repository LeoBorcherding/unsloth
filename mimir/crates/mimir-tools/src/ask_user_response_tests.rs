use super::*;

fn question() -> AskUserQuestion {
    AskUserQuestion {
        id: "path".into(),
        prompt: "Which path?".into(),
        allow_multiple: false,
        options: vec![
            AskUserOption {
                label: "src".into(),
                description: "Sources".into(),
            },
            AskUserOption {
                label: "tests".into(),
                description: "Tests".into(),
            },
        ],
    }
}
fn answer() -> AskUserAnswer {
    AskUserAnswer {
        question_id: "path".into(),
        selected_options: vec!["src".into()],
        freeform_text: None,
        none_of_above: false,
    }
}

#[tokio::test]
async fn malformed_answers_do_not_consume_the_waiting_question() {
    let runtime = crate::ToolRuntimeState::new();
    let requests = runtime.user_requests().clone();
    let wait = runtime.begin_ask_user(vec![question()]);
    let id = wait.request().id.clone();
    let mut invalid = vec![Vec::new(), vec![answer(), answer()]];
    for mutate in [
        |answer: &mut AskUserAnswer| answer.question_id = "wrong".into(),
        |answer: &mut AskUserAnswer| answer.selected_options = vec!["unknown".into()],
        |answer: &mut AskUserAnswer| answer.selected_options = vec!["src".into(), "src".into()],
        |answer: &mut AskUserAnswer| answer.selected_options = vec!["src".into(), "tests".into()],
        |answer: &mut AskUserAnswer| answer.none_of_above = true,
        |answer: &mut AskUserAnswer| {
            answer.selected_options.clear();
            answer.freeform_text = Some(" \n ".into());
        },
    ] {
        let mut candidate = answer();
        mutate(&mut candidate);
        invalid.push(vec![candidate]);
    }
    for answers in invalid {
        assert!(!requests.answer(&id, None, AskUserResponse { answers }));
        assert_eq!(requests.pending()[0].id, id);
    }
    assert!(requests.answer(
        &id,
        None,
        AskUserResponse {
            answers: vec![answer()]
        }
    ));
    assert!(wait.await.is_ok());
    assert!(!requests.answer(
        &id,
        None,
        AskUserResponse {
            answers: vec![answer()]
        }
    ));
}

#[tokio::test]
async fn accepted_long_question_controls_round_trip_without_truncation() {
    // These include the former frontend-only 128-byte ID / 1024-byte label
    // boundaries. Native question controls have no such limits.
    for (id_bytes, label_bytes) in [(128, 1024), (129, 1025), (4096, 8192)] {
        let ctx = crate::test_support::tool_context(std::env::temp_dir());
        let mut question = question();
        question.id = "q".repeat(id_bytes);
        question.options[0].label = "l".repeat(label_bytes);
        let expected = AskUserResponse {
            answers: vec![AskUserAnswer {
                question_id: question.id.clone(),
                selected_options: vec![question.options[0].label.clone()],
                freeform_text: Some("  exact note\n  ".into()),
                none_of_above: false,
            }],
        };
        let runtime = ctx.tool_runtime.clone();
        let response = expected.clone();
        let published_question = question.clone();
        ctx.extensions
            .insert(RequestPublisher(std::sync::Arc::new(move |_, request| {
                assert_eq!(request.questions, vec![published_question.clone()]);
                assert!(
                    runtime
                        .user_requests()
                        .answer(&request.id, None, response.clone())
                );
            })));
        let result = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            AskUserQuestionTool.execute(serde_json::json!({"questions": [question]}), &ctx),
        )
        .await
        .unwrap();
        assert!(!result.is_error, "{result:?}");
        assert_eq!(
            AskUserResponse::from_details(result.metadata.as_ref().unwrap()),
            Some(expected)
        );
        assert!(ctx.tool_runtime.user_requests().is_empty());
    }
}

#[test]
fn exact_multiple_none_and_freeform_controls_are_validated_without_rewriting() {
    let mut question = question();
    question.allow_multiple = true;
    let mut answer = answer();
    answer.selected_options = vec!["src".into(), "tests".into()];
    answer.freeform_text = Some("  exact note\n  ".into());
    assert!(
        validate_response(
            &[question.clone()],
            &AskUserResponse {
                answers: vec![answer.clone()]
            }
        )
        .is_ok()
    );
    answer.selected_options.clear();
    answer.none_of_above = true;
    assert!(
        validate_response(
            &[question.clone()],
            &AskUserResponse {
                answers: vec![answer.clone()]
            }
        )
        .is_ok()
    );
    question.options.clear();
    assert!(
        validate_response(
            &[question.clone()],
            &AskUserResponse {
                answers: vec![answer.clone()]
            }
        )
        .is_err()
    );
    answer.none_of_above = false;
    assert!(
        validate_response(
            &[question],
            &AskUserResponse {
                answers: vec![answer.clone()]
            }
        )
        .is_ok()
    );
    assert_eq!(answer.freeform_text.as_deref(), Some("  exact note\n  "));
}
