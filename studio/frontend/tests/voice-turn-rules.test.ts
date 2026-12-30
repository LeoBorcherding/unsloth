// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";

import { asksUser, isSocial, overSpeech, overWork, wantsAck } from "../src/features/chat/voice/voice-turn-rules.ts";

test("only greetings and thanks stay with the speech model", () => {
  for (const w of ["Hi there!", "Hello, Quinn. Can you hear me?", "Hey, how are you?", "Great, thanks a lot!", "Bye."])
    assert.equal(isSocial(w), true, w);
  for (const w of ["Yes", "Okay", "Who wrote Hamlet?", "What did you change?", "Hey, stop", "Hello world in Python", "Thanks, now push it", "Hola", ""])
    assert.equal(isSocial(w), false, w);
});

test("speech over the work: nothing the user asked for is lost", () => {
  const cases: Record<string, string[]> = {
    stop: ["Stop.", "Stop! Never mind.", "okay, stop", "Can you cancel that?", "No, wait, stop it please", "cancel the job"],
    redirect: [
      "Stop using tabs, use spaces instead",
      "Never mind the tests, just fix the login bug",
      "No wait, stop, use Python instead",
      "Actually, use Python",
      "No, I meant the other file",
      "Make it shorter",
      "Don\u2019t touch the config",
      "Stop, that's the wrong file",
    ],
    queue: [
      "Stop the web server",
      "Stop the web server and use port 80 instead",
      "Don't forget to add tests",
      "Cancel my three pm meeting in the calendar file",
      "Now do the same for a list",
      "Actually, can you also add tests?",
      "What does that function do?",
      "How do I run it?",
      "add a stop button",
    ],
    say: ["How's it going?", "Are you done yet?", "How much longer?", "What are you working on?", "Thank you!"],
    ignore: ["Mmm.", "Okay", "Got it", "Yes", "go on", "Don't stop", "No, that's fine"],
    listen: ["Wait", "Hold on"],
  };
  for (const [want, all] of Object.entries(cases)) for (const w of all) assert.equal(overWork(w), want, w);
  assert.equal(overWork("I'm on it", "Okay, I'm on it."), "ignore", "its own voice");
});

test("speech over the voice resumes it, quiets it or gets an answer", () => {
  for (const w of ["", "Mmm.", "okay", "sure", "Go on.", "Sorry, keep going"]) assert.equal(overSpeech(w, "It works."), "resume", w);
  for (const w of ["okay", "sure", "yes", "go ahead", "mm-hmm", "no"])
    assert.equal(overSpeech(w, "It works. Shall I push it?"), "answer", w);
  assert.equal(overSpeech("um", "Shall I push it?"), "resume");
  // The question had not been said yet: "okay" is not a yes to it.
  assert.equal(overSpeech("okay", "It works."), "resume");
  for (const w of ["Stop.", "Wait", "be quiet"]) assert.equal(overSpeech(w, "x"), "quiet", w);
  for (const w of ["Stop the web server", "Stop and fix the tests in utils first", "What about Linux?"])
    assert.equal(overSpeech(w, "x"), "answer", w);
  assert.equal(overSpeech("the parser is fixed", "Good news, the parser is fixed."), "resume", "its own voice");
});

test("only a job is told it is being worked on", () => {
  for (const w of ["Write a sort function", "Can you fix the build", "Now do the same for a list"]) assert.equal(wantsAck(w), true, w);
  for (const w of ["Who wrote Hamlet?", "so what does it do", "Yes", "Got it", "Can you fix it?"]) assert.equal(wantsAck(w), false, w);
});

test("a closing question is one whatever closes it", () => {
  for (const t of ["Push it?", "**Push it?**", "Push it? ", "\u304b\uff1f"]) assert.equal(asksUser(t), true, t);
  for (const t of ["Why? Because.", "", "Done."]) assert.equal(asksUser(t), false, t);
});
