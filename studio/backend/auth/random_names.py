# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Sign-in names such as brave-otter-4821 for accounts nobody named."""

import secrets

_FIRST = (
    "amber brave bright calm clever cosmic cozy crisp curious daring eager early fancy fluffy "
    "gentle golden happy honest humble jolly keen kind lively lucky mellow merry mighty misty "
    "nimble noble patient playful polite proud quick quiet rapid silver sleepy snowy steady "
    "sunny swift tidy velvet warm witty zesty"
).split()
_SECOND = (
    "acorn badger beacon birch breeze canyon cedar cloud comet coral cricket dolphin ember "
    "falcon fern finch forest fox garden glacier harbor heron island koala lantern lemur maple "
    "meadow meteor moose nebula ocean orchid otter panda pebble penguin pine planet puffin "
    "raven river robin sparrow thunder tiger walrus willow"
).split()


def random_name() -> str:
    return f"{secrets.choice(_FIRST)}-{secrets.choice(_SECOND)}-{secrets.randbelow(9000) + 1000}"
