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
