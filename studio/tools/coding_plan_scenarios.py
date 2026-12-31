# SPDX-License-Identifier: AGPL-3.0-only
"""Ticket-239 rendered plan controls; deterministic provider, real native execution.

Only provider replies and explicitly labeled browser transport losses are controlled.
No execution endpoint, native state/history, tool result, or project effect is mocked.
Model-only provider context is inspected for assertions but never saved in evidence.
"""

from __future__ import annotations

import re

from coding_recovery_scenarios import VIEW_FAULT_SCRIPT, captured_state, wait_native_terminal
from coding_ui import (
    activity_toggle,
    enter_plan_mode,
    expect_connected,
    open_saved,
    opened_id,
    prompt,
)


# Decisions the plan-actions route accepts. The composer sends only `implement`;
# the others are exercised on the route directly.
NATIVE_DECISIONS = ("implement", "implement_fresh", "save_and_stop")
# The composer's plan options, in order. Option 2 starts a new chat, not a native decision.
OPTION_LABELS = ("Implement", "Implement in a fresh chat", "Keep planning")


def proposed_plan(
    name: str,
    marker: str,
    filename: str,
    notes: int = 0,
) -> str:
    """A native parseable final-answer proposal, not a prewritten plan artifact.

    `notes` appends review notes so the rendered plan is long enough to fold
    into its transcript preview at desktop and narrow sizes.
    """
    extra = "".join(
        f"- Review note {index}: keep the change inside `{filename}`.\n"
        for index in range(1, notes + 1)
    )
    return (
        f"<proposed_plan>\n# {name}\n"
        f"## Requirements\n{marker}: create `{filename}` in this disposable project only.\n"
        "## Technical Design\nUse the native write_file and read_file tools; do not modify other files.\n"
        f"## Delivery Plan\n### 1. Implement\nWrite `{filename}` with the specified evidence marker.\n"
        "### 2. Verify\nRead the file and report completion.\n"
        + (f"## Review Notes\n{extra}" if extra else "")
        + "</proposed_plan>"
    )


def provider_context(request) -> str:
    """Inspect only message text; callers persist booleans, never this context."""
    parts = []
    for message in request.body.get("messages", []):
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(
                block["text"]
                for block in content
                if isinstance(block, dict) and isinstance(block.get("text"), str)
            )
    return "\n".join(parts)


def action_body(plan: dict, decision: str) -> dict:
    assert decision in NATIVE_DECISIONS, "Unknown plan action"
    assert isinstance(plan.get("id"), str) and plan["id"], "Native plan identity absent"
    assert isinstance(plan.get("revision"), str) and plan["revision"], "Native plan revision absent"
    return {"plan_id": plan["id"], "revision": plan["revision"], "decision": decision}


def validate_action_ack(ack: dict, conversation: str, plan: dict, decision: str) -> None:
    assert decision in NATIVE_DECISIONS, "Unknown plan action"
    assert ack["conversation_id"] == conversation, "Action ACK retargeted conversation"
    assert ack["plan_id"] == plan["id"], "Action ACK retargeted plan"
    assert ack["decision"] == decision, "Action ACK changed decision"
    request_id = ack["request_id"]
    if decision == "save_and_stop":
        assert request_id is None, "Saving a plan must not start implementation"
    else:
        assert (
            isinstance(request_id, str) and request_id
        ), "Implementation did not admit a native request"


def run_plan_scenarios(
    page,
    context,
    base,
    provider,
    first,
    second_id,
    report,
    scenario,
    snapshot,
    *,
    opening_generation,
):
    from playwright.sync_api import expect

    assert provider is not None, "Plan acceptance requires the deterministic external provider"
    conversation = opened_id(page)
    headers = {
        "Authorization": "Bearer " + page.evaluate("localStorage.getItem('unsloth_auth_token')"),
        "X-Mimir-Runtime-Generation": str(opening_generation),
    }
    prefix = base + f"/api/coding/conversations/{conversation}"
    action_url, mode_url, event_url = [
        prefix + suffix for suffix in ("/plan-actions", "/mode", "/events")
    ]
    composer = prompt(page)
    transcript = page.get_by_test_id("coding-transcript")
    status = page.get_by_test_id("coding-run-status")
    card = page.get_by_test_id("coding-current-plan")
    decisions = page.get_by_test_id("coding-plan-decision")
    # The toolbar chip exists only while native configuration reports Plan mode.
    plan_chip = page.get_by_test_id("coding-plan-mode")
    notices = page.get_by_test_id("coding-event-status")
    evidence = report.setdefault(
        "plan",
        {
            "kind": "deterministic-http-provider-real-native-plan-actions",
            "requests": [],
            "actions": [],
            "plans": [],
            "tool_identities": [],
        },
    )
    current_request = None

    def state():
        return captured_state(base, headers, conversation)

    def reopen(identifier = conversation):
        opening = open_saved(page, base, identifier, ready = False)
        headers["X-Mimir-Runtime-Generation"] = str(opening.json()["runtime_generation"])
        expect_connected(page)

    def mode(value):
        if value == "plan":
            # Entering Plan is the native `/plan` command typed into the composer
            # and run with Enter (POST .../commands), not a mode route.
            waiting = enter_plan_mode(page, base, conversation)
            assert waiting.ok, f"Native /plan command failed ({waiting.status}): {waiting.text()}"
            sent = waiting.request.post_data_json
            assert sent["name"] == "plan" and sent["tail"] == "" and sent["operation_id"], sent
            result = waiting.json()
            assert (
                result["conversation_id"] == conversation
                and result["operation_id"] == sent["operation_id"]
            )
            assert result["outcome"] == "handled", result
            expect(plan_chip).to_be_visible(timeout = 60000)
        else:
            # Leaving Plan is the chip's own control (POST .../mode build), by keyboard.
            leave = plan_chip.get_by_role("button", name = "Leave plan mode", exact = True)
            expect(leave).to_be_enabled(timeout = 60000)
            with page.expect_response(
                lambda response: response.url == mode_url and response.request.method == "POST",
                timeout = 60000,
            ) as waiting:
                leave.focus()
                leave.press("Enter")
            assert waiting.value.ok, f"Native mode change failed ({waiting.value.status})"
            assert waiting.value.request.post_data_json == {"mode": value}
            assert waiting.value.json() == {"conversation_id": conversation, "mode": value}
            expect(plan_chip).to_have_count(0, timeout = 60000)
        assert state()["configuration"]["mode"] == value

    def submit(text):
        nonlocal current_request
        composer.fill(text)
        expect(page.get_by_role("button", name = "Send", exact = True)).to_be_enabled(timeout = 60000)
        with page.expect_response(
            lambda response: response.url == prefix + "/prompts"
            and response.request.method == "POST",
            timeout = 60000,
        ) as waiting:
            composer.press("Enter")
        assert waiting.value.status == 202, f"Prompt admission failed ({waiting.value.status})"
        ack = waiting.value.json()
        assert ack["conversation_id"] == conversation and ack["request_id"]
        evidence["requests"].append(ack)
        current_request = ack["request_id"]
        return ack

    def settled(marker = None):
        assert current_request, "No native request was admitted"
        wait_native_terminal(base, headers, conversation, current_request)
        expect(status).to_have_text("Completed", timeout = 60000)
        expect(page.get_by_role("button", name = "Stop", exact = True)).to_have_count(0, timeout = 60000)
        if marker:
            # Inspecting bounded earlier history deliberately suspends live
            # transcript merging. Explicitly return to the live window before
            # asserting output from this newly completed native request.
            latest = page.get_by_role("button", name = "Jump to latest", exact = True)
            if latest.is_visible():
                latest.focus()
                latest.press("Enter")
            expect(transcript).to_contain_text(marker, timeout = 60000)
        native = state()
        assert native["active_request"] is None, "Rendered completion preceded native settlement"
        completed = next(item for item in native["requests"] if item["id"] == current_request)
        assert completed["status"] == "completed", completed
        evidence.setdefault("terminal_outcomes", []).append(
            {"request_id": current_request, "status": completed["status"]}
        )

    def plan_capture(marker, expected_status = "review_pending"):
        native = state()["plan"]
        assert native and native["status"] == expected_status, native
        assert marker in native["markdown"] and native["id"] and native["path"] and native["name"]
        assert isinstance(native["revision"], str) and native["revision"]
        evidence["plans"].append(
            {key: native[key] for key in ("id", "name", "path", "status", "revision")}
        )
        # Reading an earlier page intentionally hides the live plan until the user rejoins.
        identity = '[data-plan-id="' + native["id"] + '"]'
        # A finished plan was read in full when proposed: it stays the one-line
        # record in its proposal slot instead of rendering the whole plan again.
        finished = expected_status in ("completed", "abandoned")
        shown = page.get_by_test_id("coding-historical-plan" if finished else "coding-current-plan")
        current = shown.and_(
            page.locator(identity + '[data-plan-status="' + expected_status + '"]')
        )
        latest = page.get_by_role("button", name = "Jump to latest", exact = True)
        expect(current.or_(latest).first).to_be_visible(timeout = 60000)
        if latest.is_visible():
            latest.click()
        expect(current).to_be_visible(timeout = 60000)
        if finished:
            expect(card.and_(page.locator(identity))).to_have_count(0)
            expect(current).to_have_attribute("data-plan-view", "collapsed")
        # Every lifecycle record of one plan revision updates a single slot.
        expect(transcript.locator("section" + identity)).to_have_count(1)
        return native

    def fold_toggle():
        # The current plan is an unboxed document; only long plans fold, behind
        # one "Show full plan"/"Show less" disclosure button under the preview.
        return card.get_by_test_id("coding-plan-toggle")

    def expand():
        """Show the whole current plan by keyboard; short plans are never folded."""
        expect(card).to_have_attribute(
            "data-plan-view", re.compile("^(preview|full)$"), timeout = 60000
        )
        if card.get_attribute("data-plan-view") == "preview":
            toggle = fold_toggle()
            expect(toggle).to_have_text("Show full plan")
            toggle.focus()
            toggle.press("Enter")
            expect(toggle).to_have_attribute("aria-expanded", "true")
            expect(toggle).to_be_focused()
        expect(card).to_have_attribute("data-plan-view", "full")
        expect(card.locator("details, summary")).to_have_count(0)

    def reviewed_action(plan, decision):
        body = action_body(plan, decision)
        if decision != "save_and_stop":
            selected = state()["configuration"]
            body["expected_route"] = {key: selected[key] for key in ("provider", "model")}
        return body

    def reject(plan, decision, reason):
        response = context.request.post(
            action_url, data = reviewed_action(plan, decision), headers = headers, timeout = 60000
        )
        assert (
            response.status == 409
        ), f"Native {reason} action was not rejected ({response.status}): {response.text()}"
        evidence.setdefault("rejections", []).append(
            {
                "reason": reason,
                "plan_id": plan["id"],
                "revision": plan["revision"],
                "decision": decision,
                "status": response.status,
                "detail": response.json(),
            }
        )
        provider.assert_no_request()

    def act(plan, decision):
        """Implement through the composer's option; other native decisions on the route."""
        nonlocal current_request
        expected = reviewed_action(plan, decision)
        if decision == "implement":
            button = decisions.get_by_role("button", name = "Implement", exact = True)
            expect(button).to_be_enabled(timeout = 60000)
            with page.expect_response(
                lambda response: response.url == action_url and response.request.method == "POST",
                timeout = 60000,
            ) as waiting:
                button.focus()
                button.press("Enter")
            response = waiting.value
            assert response.request.post_data_json == expected
        else:
            response = context.request.post(
                action_url, data = expected, headers = headers, timeout = 60000
            )
        assert response.ok, f"Native plan action failed ({response.status}): {response.text()}"
        ack = response.json()
        validate_action_ack(ack, conversation, plan, decision)
        evidence["actions"].append(ack)
        if ack["request_id"]:
            current_request = ack["request_id"]
            # No request-ID readout remains; the admitted request is the one
            # rendered as Running (asserted natively once the provider sees it).
            expect(status).to_have_text("Running", timeout = 60000)
        return ack

    def tool_row(call, name, marker):
        row = page.locator(f'[data-testid="coding-tool-row"][data-call-id="{call}"]')
        if row.count() == 0:
            # A settled turn folds its activity group; open the newest folded
            # groups by keyboard until the exact native call is rendered.
            groups = page.get_by_test_id("coding-activity-group")
            for index in reversed(range(groups.count())):
                toggle = activity_toggle(groups.nth(index))
                if toggle.get_attribute("aria-expanded") != "true":
                    toggle.focus()
                    toggle.press("Enter")
                    expect(toggle).to_have_attribute("aria-expanded", "true")
                if row.count():
                    break
        expect(row).to_have_count(1, timeout = 60000)
        line = row.locator("button[aria-expanded][aria-controls]").first
        line.focus()
        if line.get_attribute("aria-expanded") != "true":
            line.press("Enter")
        expect(line).to_have_attribute("aria-expanded", "true")
        expect(row.locator(f'[id="{line.get_attribute("aria-controls")}"]')).to_be_visible()
        expect(row).to_contain_text(marker, timeout = 60000)
        # The row's public identity is its native call and invocation attributes.
        invocation = row.get_attribute("data-invocation-id")
        assert invocation and invocation not in ("undefined", "null", "not supplied"), (
            "Native invocation identity missing: " + repr(invocation)
        )
        identity = f"call {call} · invocation {invocation}"
        evidence["tool_identities"].append(
            {"call_id": call, "name": name, "public_identity": identity}
        )

    def build(request, label, filename):
        request.tool(label + "-write", "write_file", {"path": filename, "content": label + "\n"})
        followup = provider.request()
        assert filename in followup.tool_result(label + "-write")
        followup.tool(label + "-read", "read_file", {"paths": [filename]})
        followup = provider.request()
        assert label in followup.tool_result(label + "-read")
        followup.text(label + "_COMPLETED")
        settled(label + "_COMPLETED")
        assert (first / filename).read_text(encoding = "utf-8") == label + "\n"
        tool_row(label + "-write", "write_file", filename)
        tool_row(label + "-read", "read_file", label)

    def propose(name, marker, filename):
        mode("plan")
        prompt = "PLAN_CONTEXT_" + marker
        submit(prompt)
        request = provider.request()
        assert prompt in provider_context(request)
        request.text(proposed_plan(name, marker, filename))
        settled()
        return plan_capture(marker), prompt

    # Attempt a real native write while the admitted run is in Plan mode. The
    # provider reports only the proposal; it does not pre-create either artifact.
    mode("plan")
    initial = "PLAN_CONTEXT_ORIGINAL_239"
    submit(initial)
    request = provider.request()
    assert 'mode="plan"' in provider_context(request)
    request.tool(
        "plan-denied-write",
        "write_file",
        {"path": "plan-must-not-write.txt", "content": "MUST_NOT_EXIST\n"},
    )
    request = provider.request()
    refusal = request.tool_result("plan-denied-write")
    assert "Plan mode is read-only" in refusal, refusal
    assert not (first / "plan-must-not-write.txt").exists()
    request.text(proposed_plan("Keep original context", "PLAN_KEEP_239", "plan-keep.txt", notes = 24))
    settled()
    original_plan = plan_capture("PLAN_KEEP_239")
    tool_row("plan-denied-write", "write_file", "Plan mode is read-only")
    scenario(
        "A2-native-plan-write-refusal",
        "Rendered /plan command selected native Plan mode; a real write_file call was refused by native read-only policy, the exact call/invocation identities and refusal were visible, no file was created, and a native saved review plan settled",
    )

    # Mode selection changes native configuration only; the pending plan stays
    # exactly the same artifact/lifecycle and does not admit a provider request.
    mode("build")
    unchanged = state()["plan"]
    assert unchanged == original_plan
    provider.assert_no_request()
    mode("plan")
    assert state()["plan"] == original_plan
    provider.assert_no_request()
    scenario(
        "A2-mode-is-not-plan-acceptance",
        "Keyboard Leave plan mode control and typed /plan command matched authoritative native configuration without accepting, revising, or implementing the pending plan",
    )

    # Read the rendered plan in the transcript and decide within the composer.
    for width, height, label in ((1440, 1000, "desktop"), (390, 844, "narrow")):
        page.set_viewport_size({"width": width, "height": height})
        # The long plan opens as a bounded preview whose complete Markdown is
        # already rendered (folding is visual), then unfolds by keyboard.
        expect(card).to_have_attribute("data-plan-view", "preview", timeout = 60000)
        expect(card.get_by_test_id("coding-plan-content")).to_contain_text("Review note 24")
        content_height = card.get_by_test_id("coding-plan-content").evaluate(
            "el => el.clientHeight"
        )
        assert (
            content_height <= min(380, height * 0.45) + 1
        ), f"Plan preview was not bounded ({content_height}px)"
        expect(card.get_by_test_id("coding-plan-status")).to_contain_text("Ready for review")
        toggle = fold_toggle()
        expect(toggle).to_have_count(1)
        expect(toggle).to_have_attribute("aria-expanded", "false")
        snapshot(page, "plan-" + label + "-preview")
        expand()
        expect(card.get_by_role("heading", name = "Steps")).to_be_visible()
        expect(card.get_by_role("heading", name = "Review Notes")).to_be_visible()
        expect(card.get_by_test_id("coding-plan-content")).to_contain_text("PLAN_KEEP_239")
        expect(card.get_by_role("button", name = "Copy plan", exact = True)).to_be_visible()
        expect(card.get_by_role("button", name = "Implement", exact = True)).to_have_count(0)
        assert transcript.evaluate("el => el.clientHeight >= 128")
        expect(
            page.get_by_test_id("coding-composer-surface").get_by_test_id("coding-plan-decision")
        ).to_be_visible()
        previous_bottom = 0
        decisions.get_by_role("button").first.focus()
        for name in OPTION_LABELS:
            button = decisions.get_by_role("button", name = name, exact = True)
            expect(button).to_be_enabled()
            expect(button).to_be_focused()
            expect(decisions.locator("[data-selected] button[aria-keyshortcuts]")).to_be_focused()
            box = button.bounding_box()
            assert box and box["x"] >= 0 and box["x"] + box["width"] <= width
            assert box["y"] >= previous_bottom
            previous_bottom = box["y"] + box["height"]
            button.press("Tab")
            if name == "Implement in a fresh chat":
                model_picker = decisions.get_by_test_id("coding-plan-fresh-model")
                expect(model_picker).to_be_focused()
                model_picker.press("Tab")
        # Arrow navigation skips the model picker. Enter must keep planning
        # even though the keyboard started on Implement.
        decisions.get_by_role("button", name = "Implement", exact = True).focus()
        page.keyboard.press("ArrowDown")
        page.keyboard.press("ArrowDown")
        expect(decisions.get_by_role("button", name = "Keep planning", exact = True)).to_be_focused()
        page.keyboard.press("Enter")
        expect(composer).to_be_focused()
        toggle.focus()
        expect(toggle).to_have_text("Show less")
        toggle.press("Space")
        expect(card).to_have_attribute("data-plan-view", "preview")
        expect(toggle).to_have_attribute("aria-expanded", "false")
        expect(toggle).to_be_focused()
        expect(toggle).to_be_in_viewport(ratio = 1)
        toggle.press("Enter")
        expect(card).to_have_attribute("data-plan-view", "full")
        expect(toggle).to_be_focused()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        snapshot(page, "plan-" + label + "-review-keyboard")
        # Leave the preview folded for the next viewport, by keyboard.
        toggle.press("Space")
        expect(card).to_have_attribute("data-plan-view", "preview")
        composer.scroll_into_view_if_needed()
        expect(composer).to_be_in_viewport(ratio = 0.9)
        snapshot(page, "plan-" + label + "-composer-reachable")
    page.set_viewport_size({"width": 1440, "height": 1000})
    reopen(second_id)
    reopen()
    restored = plan_capture("PLAN_KEEP_239")
    assert restored == original_plan
    expand()
    expect(transcript).to_contain_text(initial)
    scenario(
        "A10-plan-keyboard-focus-layout",
        "1440x1000 and 390x844: the long current plan rendered unboxed as a viewport-bounded preview with its complete Markdown in the document; Show full plan/Show less unfolded and folded it with Enter/Space while retaining focus; each action was keyboard-focusable inside the viewport; native plan content and identity survived deliberate saved-history reopen",
    )

    stale = dict(original_plan, id = "definitely-not-the-current-native-plan")
    reject(stale, "implement", "stale-plan-id")
    # Keep the revision well-formed so native current-artifact validation, not
    # transport syntax validation, is what rejects this action.
    stale_revision = original_plan["revision"][:-1] + (
        "0" if original_plan["revision"][-1] != "0" else "1"
    )
    reject(dict(original_plan, revision = stale_revision), "implement", "stale-plan-revision")
    assert state()["plan"] == original_plan
    scenario(
        "A2-stale-plan-validation",
        "Authenticated coding route rejected a mismatched native plan ID and revision with 409, left the exact current plan untouched and reached no provider",
    )

    # A second held Plan prompt creates real native busy admission, not a timer
    # pretending the implementation is active. Controls expose disabled reasons.
    busy_ack = submit("PLAN_BUSY_NATIVE_239")
    held = provider.request()
    expect(status).to_have_text("Running", timeout = 60000)
    expand()
    # Only Keep planning stays: it moves to the prompt and needs no admission.
    for name in OPTION_LABELS[:2]:
        expect(decisions.get_by_role("button", name = name, exact = True)).to_have_count(0)
    expect(decisions.get_by_role("button", name = "Keep planning", exact = True)).to_be_enabled()
    expect(decisions).to_contain_text(re.compile("busy|running|wait|active", re.I))
    for decision in NATIVE_DECISIONS:
        reject(original_plan, decision, "native-busy")
    assert state()["active_request"] == busy_ack["request_id"]
    # Native configuration may select the next mode while work is active. This
    # direct authenticated coding command must not rewrite the admitted Plan run.
    changed = context.request.post(mode_url, data = {"mode": "build"}, headers = headers, timeout = 60000)
    assert changed.ok and changed.json() == {"conversation_id": conversation, "mode": "build"}
    expect(plan_chip).to_have_count(0, timeout = 60000)
    held.tool(
        "plan-running-denied-write",
        "write_file",
        {"path": "plan-running-must-not-write.txt", "content": "MUST_NOT_EXIST\n"},
    )
    followup = provider.request()
    assert "Plan mode is read-only" in followup.tool_result("plan-running-denied-write")
    assert not (first / "plan-running-must-not-write.txt").exists()
    followup.text("PLAN_BUSY_COMPLETED_239")
    settled("PLAN_BUSY_COMPLETED_239")
    assert state()["plan"] == original_plan and state()["configuration"]["mode"] == "build"
    tool_row("plan-running-denied-write", "write_file", "Plan mode is read-only")
    scenario(
        "A2-native-busy-plan-controls",
        "All three native plan decisions were rejected by native busy admission while a real provider turn was held; the rendered card offered only Keep planning with the busy reason and current request/plan identities were unchanged",
    )
    scenario(
        "A2-mode-does-not-rewrite-running-plan",
        "Authenticated mode command selected authoritative Build for future work while the existing native Plan request still refused a real write_file; exact running request settled without changing or accepting its pending plan",
    )

    ack = act(original_plan, "implement")
    request = provider.request()
    assert (
        state()["active_request"] == ack["request_id"]
    ), "Rendered action admitted a different native request"
    text = provider_context(request)
    assert initial in text, "Current-context implementation lost the original prompt"
    assert (
        original_plan["markdown"] in text
    ), "Current-context implementation lost the proposed plan"
    # Native current-context guidance refers to the already-visible proposal;
    # only fresh handoff adds an accepted_plan checkpoint wrapper.
    assert "The user accepted the plan you proposed. Implement it now." in text
    assert (
        original_plan["path"] in text
    ), "Implementation guidance targeted a different plan artifact"
    expect(plan_chip).to_have_count(0, timeout = 60000)
    assert state()["configuration"]["mode"] == "build"
    build(request, "PLAN_KEEP_NATIVE_239", "plan-keep.txt")
    completed = plan_capture("PLAN_KEEP_239", "completed")
    assert completed["id"] == original_plan["id"]
    reject(original_plan, "implement", "completed-plan-replay")
    evidence.setdefault("context_outcomes", []).append(
        {
            "decision": "implement",
            "request_id": ack["request_id"],
            "prior_context_retained": True,
            "mode": "build",
        }
    )
    scenario(
        "A2-implement-current-context",
        "Keyboard Implement admitted the exact native plan/request, retained original provider context, switched to authoritative Build, executed real write/read tools, settled Completed, and refused completed-plan replay",
    )

    fresh_plan, fresh_prompt = propose(
        "Fresh context implementation", "PLAN_FRESH_239", "plan-fresh.txt"
    )
    assert fresh_plan["id"] != original_plan["id"]
    reject(original_plan, "implement_fresh", "superseded-plan")
    ack = act(fresh_plan, "implement_fresh")
    request = provider.request()
    assert (
        state()["active_request"] == ack["request_id"]
    ), "Rendered action admitted a different native request"
    text = provider_context(request)
    assert (
        initial not in text and fresh_prompt not in text
    ), "Fresh implementation retained earlier model context"
    assert "PLAN_FRESH_239" in text and "<accepted_plan>" in text
    assert state()["configuration"]["mode"] == "build"
    expect(plan_chip).to_have_count(0, timeout = 60000)
    build(request, "PLAN_FRESH_NATIVE_239", "plan-fresh.txt")
    completed = plan_capture("PLAN_FRESH_239", "completed")
    assert completed["id"] == fresh_plan["id"]
    expect(transcript).to_contain_text(initial)
    expect(transcript).to_contain_text(fresh_prompt)
    evidence["context_outcomes"].append(
        {
            "decision": "implement_fresh",
            "request_id": ack["request_id"],
            "prior_context_retained": False,
            "public_history_retained": True,
            "mode": "build",
        }
    )
    scenario(
        "A2-implement-fresh-context",
        "Native fresh-plan action admitted an exact request in Build with accepted plan but neither earlier prompt in model context; real write/read settled Completed while public conversation history remained inspectable",
    )

    save_plan, save_prompt = propose(
        "Save without implementation", "PLAN_SAVE_239", "plan-save-must-not-exist.txt"
    )
    act(save_plan, "save_and_stop")
    expect(plan_chip).to_have_count(0, timeout = 60000)
    saved = plan_capture("PLAN_SAVE_239", "saved_stopped")
    assert saved["id"] == save_plan["id"] and state()["active_request"] is None
    provider.assert_no_request()
    assert not (first / "plan-save-must-not-exist.txt").exists()
    reject(save_plan, "save_and_stop", "saved-plan-replay")
    # A reload starts a new rendered view; it must reconstruct the native saved
    # lifecycle rather than treat the previous plan proposal as actionable/live.
    page.reload()
    reopen()
    assert plan_capture("PLAN_SAVE_239", "saved_stopped") == saved
    # A plan an earlier session saved reads as ready for review, with the same decision.
    expect(card.get_by_test_id("coding-plan-status")).to_contain_text("Ready for review")
    expect(transcript).to_contain_text(save_prompt)
    for name in OPTION_LABELS:
        expect(decisions.get_by_role("button", name = name, exact = True)).to_be_enabled()
    expect(page.get_by_role("button", name = "Save and stop", exact = True)).to_have_count(0)
    provider.assert_no_request()
    snapshot(page, "plan-saved-stopped-reopened")
    evidence["context_outcomes"].append(
        {
            "decision": "save_and_stop",
            "request_id": None,
            "mode": "build",
            "implementation_started": False,
            "saved_history_reopened": True,
        }
    )
    scenario(
        "A2-save-stop-history",
        "Native save-and-stop persisted the exact artifact as saved-stopped in Build without any provider call, request admission or file write; actual reload/reopen retained identity/content/status and showed the saved current plan as ready for review with the composer's three options",
    )

    lost_plan, _ = propose(
        "Lost acknowledgement implementation", "PLAN_LOST_ACK_239", "plan-lost-ack.txt"
    )
    page.add_init_script(VIEW_FAULT_SCRIPT)
    page.evaluate(VIEW_FAULT_SCRIPT)
    page.reload()
    reopen()
    expand()
    lost_action = reviewed_action(lost_plan, "implement")
    outage = {"active": True}
    deliveries = []
    attempts = []

    def block_reconnect(route):
        route.abort("connectionreset") if outage["active"] else route.continue_()

    def count_action(request):
        if request.url == action_url and request.method == "POST":
            attempts.append(request.post_data_json)

    def lose_ack(route):
        assert route.request.post_data_json == lost_action
        response = route.fetch(timeout = 60000)
        assert response.ok, response.text()
        ack = response.json()
        validate_action_ack(ack, conversation, lost_plan, "implement")
        deliveries.append(ack)
        route.abort("connectionreset")  # Native acceptance happened; only ACK delivery is lost.

    page.on("request", count_action)
    page.route(event_url, block_reconnect)
    page.route(action_url, lose_ack, times = 1)
    try:
        page.evaluate("window.codingDropView = true")
        page.get_by_role("button", name = "Implement", exact = True).focus()
        page.keyboard.press("Enter")
        # Pump browser callbacks until the real ACK has been dropped before
        # waiting synchronously on the external provider's queue. Only the lost
        # ACK raises this request-status alert; the view-drop banner alone does not.
        unconfirmed = notices.get_by_role("alert").filter(has_text = "couldn't confirm")
        expect(unconfirmed).to_contain_text("work may still be running", timeout = 60000)
        request = provider.request()
        assert len(deliveries) == 1
        current_request = deliveries[0]["request_id"]
        evidence["actions"].append(dict(deliveries[0], acknowledgement_lost = True))
        expect(unconfirmed).to_be_visible(timeout = 60000)
        for name in OPTION_LABELS[:2]:
            expect(page.get_by_role("button", name = name, exact = True)).to_have_count(0)
        for width, height, label in ((1440, 1000, "desktop"), (390, 844, "narrow")):
            page.set_viewport_size({"width": width, "height": height})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            snapshot(page, "plan-" + label + "-uncertain-action")
        page.set_viewport_size({"width": 1440, "height": 1000})
        # Complete real tools while the browser remains disconnected. Native
        # settlement is independently observed; it is not inferred from a file.
        request.tool(
            "PLAN_LOST_ACK_239-write",
            "write_file",
            {"path": "plan-lost-ack.txt", "content": "PLAN_LOST_ACK_NATIVE_239\n"},
        )
        followup = provider.request()
        assert "plan-lost-ack.txt" in followup.tool_result("PLAN_LOST_ACK_239-write")
        followup.tool("PLAN_LOST_ACK_239-read", "read_file", {"paths": ["plan-lost-ack.txt"]})
        followup = provider.request()
        assert "PLAN_LOST_ACK_NATIVE_239" in followup.tool_result("PLAN_LOST_ACK_239-read")
        followup.text("PLAN_LOST_ACK_COMPLETED_239")
        wait_native_terminal(base, headers, conversation, deliveries[0]["request_id"])
        assert (first / "plan-lost-ack.txt").read_text(
            encoding = "utf-8"
        ) == "PLAN_LOST_ACK_NATIVE_239\n"
        page.evaluate("window.codingDropView = false")
        outage["active"] = False
        expect_connected(page)
        settled("PLAN_LOST_ACK_COMPLETED_239")
        # settled() matched the exact accepted request natively; no request-ID readout remains.
        assert (
            state()["requests"][-1]["id"] == deliveries[0]["request_id"]
        ), "Reconnect reconciled a different native request"
        recovered = plan_capture("PLAN_LOST_ACK_239", "completed")
        assert recovered["id"] == lost_plan["id"] and state()["configuration"]["mode"] == "build"
        expect(plan_chip).to_have_count(0, timeout = 60000)
        assert attempts == [lost_action], "Uncertain plan command was replayed"
        provider.assert_no_request()
        tool_row("PLAN_LOST_ACK_239-write", "write_file", "plan-lost-ack.txt")
        tool_row("PLAN_LOST_ACK_239-read", "read_file", "PLAN_LOST_ACK_NATIVE_239")
        snapshot(page, "plan-action-reconciled")
        evidence["lost_ack"] = {
            "action_attempts": len(attempts),
            "accepted": deliveries[0],
            "authoritative_status": recovered["status"],
            "native_terminal_observed": True,
        }
        scenario(
            "A7-uncertain-plan-action-reconnect",
            "Real native implementation ACK was lost after acceptance and view transport disconnected; UI withheld another plan action at desktop/narrow sizes; automatic authoritative reconnect recovered exact plan/request/mode and Completed real tools, with one POST and no provider replay",
        )
    finally:
        outage["active"] = False
        page.evaluate("window.codingDropView = false")
        page.unroute(event_url, block_reconnect)
        page.unroute(action_url, lose_ack)
        page.remove_listener("request", count_action)
    reject(lost_plan, "implement", "lost-ack-accepted-command-replay")
    page.reload()
    reopen()
    final_plan = plan_capture("PLAN_LOST_ACK_239", "completed")
    assert final_plan["id"] == lost_plan["id"]
    # The implemented current plan is a quiet record; its text opens on request.
    final_record = page.get_by_test_id("coding-historical-plan").and_(
        page.locator('[data-plan-id="' + lost_plan["id"] + '"]')
    )
    expect(final_record.get_by_test_id("coding-plan-status")).to_contain_text("Done")
    expect(final_record.get_by_test_id("coding-plan-content")).to_have_count(0)
    final_record.get_by_test_id("coding-plan-toggle").press("Enter")
    expect(final_record.get_by_test_id("coding-plan-content")).to_contain_text("PLAN_LOST_ACK_239")
    final_record.get_by_test_id("coding-plan-toggle").press("Enter")
    expect(final_record.get_by_test_id("coding-plan-content")).to_have_count(0)
    for name in OPTION_LABELS:
        expect(page.get_by_role("button", name = name, exact = True)).to_have_count(0)
    for old_plan, marker, lifecycle, lifecycle_label in (
        (original_plan, "PLAN_KEEP_239", "completed", "Done"),
        (save_plan, "PLAN_SAVE_239", "saved_stopped", "Saved"),
    ):
        history = (
            page.get_by_test_id("coding-historical-plan")
            .and_(page.locator('[data-plan-id="' + old_plan["id"] + '"]'))
            .last
        )
        expect(history).to_be_visible(timeout = 60000)
        # A historical record is one line: identity and lifecycle, plan text on request.
        expect(history).to_have_attribute("data-plan-status", lifecycle)
        expect(history.get_by_test_id("coding-plan-status")).to_contain_text(lifecycle_label)
        toggle = history.get_by_test_id("coding-plan-toggle")
        expect(toggle).to_have_count(1)
        expect(toggle).to_contain_text(old_plan["name"])
        toggle.focus()
        if toggle.get_attribute("aria-expanded") != "true":
            expect(history).to_have_attribute("data-plan-view", "collapsed")
            expect(history.get_by_test_id("coding-plan-content")).to_have_count(0)
            toggle.press("Enter")
        expect(toggle).to_have_attribute("aria-expanded", "true")
        expect(toggle).to_be_focused()
        expect(history).to_have_attribute("data-plan-view", "full")
        expect(history.get_by_test_id("coding-plan-content")).to_contain_text(marker)
        # Inspection only: the disclosure and Copy, never a plan decision.
        for name in OPTION_LABELS:
            expect(history.get_by_role("button", name = name, exact = True)).to_have_count(0)
        expect(history.get_by_role("button")).to_have_count(2)
        expect(history.get_by_role("button", name = "Copy plan", exact = True)).to_be_visible()
        toggle.scroll_into_view_if_needed()
        expect(toggle).to_be_in_viewport(ratio = 1)
        expect(history.get_by_test_id("coding-plan-content")).to_be_in_viewport()
        snapshot(page, "plan-history-" + marker.lower())
        toggle.press("Space")
        expect(toggle).to_have_attribute("aria-expanded", "false")
        expect(toggle).to_be_focused()
        expect(history.get_by_test_id("coding-plan-content")).to_have_count(0)
        toggle.press("Enter")
        expect(history.get_by_test_id("coding-plan-content")).to_contain_text(marker)
    snapshot(page, "plan-historical-content-reopened")
    scenario(
        "A2-historical-plan-lifecycle",
        "After reload/reopen and newer plan implementation, one slot per plan identity at its proposal; historical one-line records (including the implemented current plan) preserved original native plan identities, names and completed/saved-stopped lifecycles, opened and closed by keyboard to their full content with focus retained, and exposed only disclosure and Copy, never plan actions",
    )
    provider.assert_no_request()
    evidence["status"] = "passed"
