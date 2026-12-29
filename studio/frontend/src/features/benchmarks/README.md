# Benchmarks: chat sessions

Most prompt sets on the Benchmarks page send one prompt per request. The two **chat session** sets
replay short conversations instead, built by chat's own request builders, so a run measures the
model the way a person uses it in Unsloth Studio / Desktop chat: the system prompt, the history,
the tool, MCP and RAG switches, the reasoning fields, and (for the image set) the pictures.

| set | what each conversation is |
|---|---|
| Chat session | four text turns; later turns lean on earlier answers |
| Chat session with images | four turns that attach pictures and ask about them again later |

Each lane of a run starts its own conversation and plays its turns in order. Every turn goes to
`/v1/chat/completions` with chat's event channel, so the backend runs the same prompt injection
and tools it runs for chat.

## The pictures

The image set's pictures are drawn in the browser from small shape lists in
[`lib/session-images.ts`](lib/session-images.ts), so the app ships no image files. Their text is
in the app's own Inter font, not a system one, so every machine draws the same picture; only the
smoothing of the edges can differ. Each question has one checkable answer (the counts, values and text are
pinned in `tests/benchmarks-session-images.test.ts`), so a reply also shows whether the model
actually read the picture.

| | picture | size | asked |
|---|---|---|---|
| ![](docs/session-images/orders-last-week.png) | Bakery orders, last week | 640 x 480 | what the chart says |
| ![](docs/session-images/price-board.png) | The counter's price board, 24 items | 1280 x 960 | the dearest item, how many cost under $3 |
| ![](docs/session-images/orders-this-week.png) | Bakery orders, this week | 640 x 480 | what changed; then plot both weeks and check the plot with `view_image` |
| ![](docs/session-images/garden-plan.png) | A garden plot with four beds | 640 x 480 | what's planted where, shade, watering |
| ![](docs/session-images/shapes.png) | 3 circles, 2 squares, 4 triangles | 640 x 480 | count each kind and its colour |
| ![](docs/session-images/poster.png) | "UNSLOTH MOTORS" poster | 640 x 480 | read it word for word |

The price board is the one large, detailed picture, so the cost of encoding a big image shows up
in the bakery conversation's numbers. That conversation carries three pictures by its third turn,
because chat replays earlier pictures with the history.

The PNGs in `docs/session-images/` are previews for this page only; the app draws its own. Re-export
the matching preview when a scene changes.

### Limits and failures

- A picture is drawn once per page load and shared by every lane. The largest canvas is about
  5 MB while it draws, and the picture sent is under 200 KB.
- A model that can't read images stops the run before it starts, with chat's own message. A row
  that loads with vision off is skipped with the same message.
- The first picture is drawn before any row runs, so a browser that can't draw it stops the run there.
  If a later one can't be drawn, or the server runs out of memory or context on a turn, that row fails
  with the error, as with any other prompt set.

## Benchmarking a model chat hasn't loaded

A sweep can measure a model other than chat's. Its turns are built from chat's state with that
model in it ([`lib/session-target.ts`](lib/session-target.ts)): the capabilities its status
reports, and the tool, thinking, effort and preserve-thinking switches chat would set when loading
it. A reasoning or tool model isn't measured with a text-only chat model's switches. The run
preview says so: "Chat's switches for this model, read when it loads".
