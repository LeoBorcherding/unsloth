// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { completeChat } from "../api/chat-api";
import type { OpenAIChatCompletionsRequest } from "../types/api";
import { HEARD_TURN_TEXT, isHeardTurn } from "./heard-turn";
import { lastUserText, withLastUserText } from "./voice-agent";

const TRANSCRIBE_PROMPT = "Write down exactly what the speaker says. Reply with the words only.";

/** The backend refuses a clip beside an image or video, so the chat model writes the clip down first. */
export async function heardTurnAsText(
  payload: OpenAIChatCompletionsRequest,
  signal: AbortSignal | undefined,
): Promise<OpenAIChatCompletionsRequest> {
  if (!payload.audio_base64 || !(payload.image_base64 || payload.video_base64)) return payload;
  const words = (
    await completeChat(
      {
        model: payload.model,
        messages: [
          { role: "system", content: TRANSCRIBE_PROMPT },
          { role: "user", content: "Transcribe this audio." },
        ],
        audio_base64: payload.audio_base64,
        max_tokens: 256,
        temperature: 0,
        enable_thinking: false,
        enable_tools: false,
        tool_choice: "none",
        enabled_tools: [],
      },
      { signal, failure: "The chat model could not write down the voice turn." },
    )
  ).trim();
  const typed = lastUserText(payload.messages);
  const text = isHeardTurn(typed) ? words || HEARD_TURN_TEXT : [typed, words].filter(Boolean).join(" ");
  return {
    ...payload,
    messages: withLastUserText(payload.messages, text),
    audio_base64: undefined,
    extra_audio_base64: undefined,
  };
}
