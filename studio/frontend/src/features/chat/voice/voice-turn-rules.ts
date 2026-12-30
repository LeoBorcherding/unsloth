// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// What a spoken turn asks for in voice agent mode, read from its words. Rules, not the speech model: it lost
// answers ("yes") as small talk. Anything unclear goes to the chat model, so a miss costs a moment, not the request.

import { isHoldOn } from "./laya-outcomes.ts";
import { isAcknowledgement, isBackchannel, isReplyEcho } from "./turn-complete.ts";

const plain = (words: string) => words.replace(/[\u2018\u2019]/g, "'").trim();

const LEAD = "^\\W*(?:(?:ok(?:ay)?|no|hey|wait|please|just|sorry|well|oh|um+|uh+|so|can you|could you)\\b\\W*)*";
const STOP = "(?:stop|cancel|abort|halt|quit|never ?mind|forget (?:about )?it)\\b";
const STOP_TAIL =
  "(?:it|that|this|now|right|please|everything|all|of|for|the|working|talking|speaking|run|task|job|request|thanks|thank you|what you're doing)\\b";

const BARE_STOP = new RegExp(`${LEAD}(?:${STOP}\\W*(?:${STOP_TAIL}\\W*)*)+$`, "i");
const STARTS_STOP = new RegExp(`${LEAD}${STOP}`, "i");
// "Stop the web server" names something to stop: a request, not a correction.
const STOPS_A_THING = new RegExp(`${LEAD}(?:stop|cancel|abort|halt|quit)\\s+(?:the|my|a|an|all|any|those|these)\\b[^,.;]*\\W*$`, "i");
const CORRECTION = new RegExp(
  `${LEAD}(?:actually|instead|rather|i mean|i meant|not that|scratch that|that's (?:wrong|not)|that is (?:wrong|not)|` +
    "don't|do not|switch to|(?:change|make) (?:it|that|this))\\b",
  "i",
);
const SAYS_NO = /^\W*no\b\W+(?!(?:problem|worries|rush|thanks|thank you|that's (?:fine|ok(?:ay)?|good))\b)\w+\W+\w+/i;
const INSTEAD = /\binstead\W*$/i;
const NOT_CORRECTION = /\b(?:don't (?:worry|stop|forget)|also|after(?:wards| that)|when you're done|next)\b/i;
const GO_ON =
  /^\W*(?:(?:ok(?:ay)?|yes|yeah|no|sorry|please)\b\W*)*(?:go on|go ahead|continue|keep going|carry on|keep talking|don't stop|(?:that's|it's) (?:fine|ok(?:ay)?|good))\W*$/i;
const HUSH = /^\W*(?:(?:ok(?:ay)?|please|just)\b\W*)*(?:be quiet|quiet|hush|shut up|enough|that's enough)\W*(?:please|now|thanks)?\W*$/i;
const YES_NO_SOUND = /^\W*(?:mhm+|mm+-?hm+|uh-?huh|uh-?uh)\W*$/i;

const STATUS = new RegExp(
  `${LEAD}(?:how(?:'s| is) (?:it|that|this|everything) (?:going|coming)(?: along)?|how(?:'s| is) (?:the |your )?progress|` +
    "are you (?:done|finished|still (?:there|working|on it))|is (?:it|that) (?:done|ready|finished)|" +
    "what are you (?:doing|working on|up to)|where are you(?: at)?|how (?:much )?long(?:er)?(?: will (?:it|that|this) take| left| to go)?|" +
    "what's (?:the status|happening|going on)|any (?:progress|luck|updates?)|status(?: update)?)" +
    "(?: (?:right now|now|yet|so far|with (?:it|that|this)))*\\W*$",
  "i",
);

const SOCIAL_PHRASE =
  "(?:hi|hello|hey|howdy|yo)(?: there| again)?|good (?:morning|afternoon|evening|night)|" +
  "how are you(?: doing)?(?: today)?|how's it going|what's up|can you hear me|nice to meet you|" +
  "thanks(?: a lot| so much)?|thank you(?: so much| very much)?|cheers|(?:i )?appreciate it|" +
  "bye(?: bye)?|goodbye|see you(?: later)?|talk to you later|you're welcome|no problem|no worries";
const SOCIAL = new RegExp(`^\\W*(?:(?:oh|well|okay|ok|great|perfect|awesome|nice|and|so)\\b\\W*)*(?:(?:${SOCIAL_PHRASE})\\b\\W*)+$`, "i");
const NAMED_GREETING = /^(\W*(?:[Hh]i|[Hh]ello|[Hh]ey)(?: there)?),? \p{Lu}\p{Ll}+(?=[.,!?]|$)/u;

/** Greetings and thanks and nothing else: all the speech model answers itself. */
export function isSocial(words: string): boolean {
  return SOCIAL.test(plain(words).replace(NAMED_GREETING, "$1"));
}

/** Whether this ends by asking the user something, so a "yes" or "okay" after it is an answer. */
export function asksUser(text: string): boolean {
  return /[?\uff1f]["'\u201d\u2019)*_\s]*$/.test(text);
}

export function wantsStop(words: string): boolean {
  return BARE_STOP.test(plain(words));
}

/** Changes the work under way, so finishing that first would waste it. */
export function redirects(words: string): boolean {
  const said = plain(words);
  if (!said || wantsStop(said) || STOPS_A_THING.test(said)) return false;
  if (STARTS_STOP.test(said)) return true;
  if (NOT_CORRECTION.test(said)) return false;
  return CORRECTION.test(said) || SAYS_NO.test(said) || INSTEAD.test(said);
}

const QUESTION =
  /^\W*(?:(?:ok(?:ay)?|so|and|well|hey|but)\b\W*)*(?:what|how|why|who|where|when|which|is|are|was|were|do|does|did|has|have|should)\b/i;

/** "I'm on it" suits a job. Before the answer to a question, or after a "yes", it is one line too many. */
export function wantsAck(words: string): boolean {
  const said = plain(words);
  return !asksUser(said) && !QUESTION.test(said) && !isAcknowledgement(said, "") && said.split(/\s+/).length > 2;
}

export type WorkSpeech = "ignore" | "stop" | "listen" | "redirect" | "say" | "queue";

/** Speech while the chat model works. `aloud` is what the voice said lately: its own words can leak into the mic. */
export function overWork(words: string, aloud = ""): WorkSpeech {
  const said = plain(words);
  if (isReplyEcho(said, aloud)) return "ignore";
  if (wantsStop(said)) return "stop";
  if (isBackchannel(said) || isAcknowledgement(said, "") || GO_ON.test(said) || HUSH.test(said)) return "ignore";
  if (isHoldOn(said)) return "listen";
  if (STATUS.test(said) || isSocial(said)) return "say";
  return redirects(said) ? "redirect" : "queue";
}

/** Speech over the voice itself. `aloud` is what the user had heard by then, so only a question they heard is answered. */
export function overSpeech(words: string, aloud: string): "resume" | "quiet" | "answer" {
  const said = plain(words);
  if (!said || isReplyEcho(said, aloud)) return "resume";
  if (wantsStop(said) || isHoldOn(said) || HUSH.test(said)) return "quiet";
  const sound = isBackchannel(said) && !YES_NO_SOUND.test(said);
  if (sound) return "resume";
  if (asksUser(aloud)) return "answer";
  return isBackchannel(said) || isAcknowledgement(said, aloud) || GO_ON.test(said) ? "resume" : "answer";
}
