# Modifications to upstream MiroFish

This repository is a modified version of MiroFish (<https://github.com/666ghj/MiroFish>),
licensed under the GNU Affero General Public License v3 (see `LICENSE`). Upstream
copyright and license notices are kept unchanged.

- **Upstream:** <https://github.com/666ghj/MiroFish>
- **Base:** upstream commit `7657031ac01184afe2cb220f5ee3545573b5e843` (2026-10-02).
- **Modified by:** Organtis, from 2026-11-15 to 2026-12-07.
- **Purpose:** run the MiroFish backend as an internal, token-authenticated simulation API
  called by another service.

Modified files carry a short dated "Mirai app fork" note. The frontend, upstream's
`Dockerfile` and `docker-compose.yml` are unchanged.

## Areas changed

- **Authentication and error handling:** every route except `/health` requires a bearer
  token (`ENGINE_API_TOKEN`); CORS is removed; no default `SECRET_KEY`; the server refuses to
  start without both; tracebacks are logged server-side and never returned; request bodies
  and scenario text are not logged.
- **Path validation:** project, simulation, report, task and graph ids are validated before
  they are used to build file paths; deletes never follow symlinks.
- **Data deletion:** deleting a project also removes its simulations and reports.
- **Log retention:** engine logs rotate daily and are pruned after
  `ENGINE_LOG_RETENTION_DAYS`; finished in-memory tasks are dropped after 24 hours.
- **JSON source ingest with provenance:** the ontology endpoint accepts research sources as
  JSON (with limits), and graph episodes record which source they came from.
- **Graph and agent snapshots:** read-only endpoints that return the knowledge graph with
  source numbers and the simulated agents (handle, tagline, the entity each is modelled on)
  with their posts; a graph entity names its agent by the same handle. Graph entities and
  relationships carry when they entered the graph, so a graph still being built can be shown.
- **Fixed round counts per mode:** the caller can fix simulated hours and minutes per round
  (and the number of agents), overriding the LLM's proposal, with upper bounds.
- **Simulation lifecycle:** simulations exit after their last round instead of waiting for
  interview commands. Concurrent start requests for one simulation launch at most one run
  (the others get 409). A prepare request that would rewrite the configuration gets 409
  while a start is in progress or a run is active. Concurrent prepare requests share one
  preparation task; a task without progress for `ENGINE_PREPARE_ABANDON_MINUTES` (default
  10), or a request with `force_regenerate`, replaces it. The replaced task is marked failed
  with `replaced_by` (the new task id) in its result, and its preparation stops before
  its next write or LLM call. The entity count is saved as soon as entities are read, so
  the realtime profiles endpoint reports the expected number of agents while they are
  generated, and the profiles file is replaced whole after each persona (a temporary file
  and `os.replace`), so that endpoint never reads a half-written file. Simulation config
  generation reports progress between its LLM calls. Its LLM client has a per-request timeout (`ENGINE_LLM_TIMEOUT_SECONDS`,
  default 180) and no SDK retries, so one config step that keeps timing out takes at most
  three attempts plus 12 s of back-off (about 9.2 minutes at the default); a replaced
  preparation makes no further attempt.
- **Per-stage model selection:** optional model names for agents, report and preparation
  stages, each defaulting to `LLM_MODEL_NAME`.
- **Agent memory window:** each simulated agent's chat history is bounded
  (`AGENT_MEMORY_WINDOW`) and trimmed append-only so prompt prefixes stay stable.
- **Feed comment cap:** each post in an agent's feed shows only its newest comments
  (`FEED_MAX_COMMENTS_PER_POST`), and the feed is serialised as compact JSON.
- **Feed ranker option:** `OASIS_TWITTER_RECSYS=random` selects a model-free Twitter feed
  ranker.
- **Token usage accounting:** LLM token usage can be recorded per run (`X-MiroFish-Run`
  header) and read or cleared through `/api/usage/<run>`. Graph memory (Zep) calls are
  recorded the same way: episodes added (count, size in bytes and the episode credits that
  size uses) and graph searches, returned under `zep` (never the text or the query). Batch
  items are counted once the batch is processed, including items confirmed after an
  ambiguous add; a draft that never runs is not counted. Sizes are the UTF-8 bytes of the
  episode data (or message content) only, an unverified assumption about what the
  provider bills. The figures are a lower bound (a request retried inside the SDK counts
  once).
- **Run id in logs:** every engine log line, including those of request handlers,
  background tasks and the simulation subprocess, shows the caller's run id
  (`X-MiroFish-Run`) as `run=<id>`, or `run=-` when there is none.
- **Report and source citations:** the report agent reads what agents actually posted, keeps
  only verbatim quotes of agent posts, and treats graph facts as research background.
- **Agent identity:** agents are the graph's entities, as upstream builds them, and each
  goes by a short handle made from its entity's name, an underscore and three digits
  (`northbridge_times_462`: the name's words separated by underscores too, since
  2026-11-28; lowercase ASCII, at most 21 characters, deterministic per entity,
  unique within a run). The handle names the
  agent in its profile, the action log, the config, the snapshots, report quotes and
  interviews; each agent also has a one-line tagline. The profile endpoints add `handle`
  and `tagline` to every row (`name` stays the entity's name for OASIS, and never names an
  agent in the action log, the live feed's post and comment authors, or interviews: an
  agent missing from the config goes by its OASIS handle). Persona prompts
  mark the agent as a simulated agent modelled on the entity, forbid its official voice
  and private details about real people, and every persona ends with a fixed
  simulated-account sentence. Named private individuals become agents as upstream builds
  them, under the same handle rule; the screen that left them out before personas
  (added 2026-11-27, with `error_code` `NO_PUBLIC_AGENTS` when nobody was left) was
  removed on 2026-12-07. Taglines follow the run's language (2026-12-07): outside a `zh`
  run, a tagline or bio sentence with Han, Hiragana, Katakana or Hangul characters is not
  used (the tagline falls back to the bio, then to the entity type), and the persona
  prompts give an English example tagline and ask for the country in the run's language
  instead of in Chinese. A missing country (rule-based institution profiles and the Reddit
  profile export) is "an unspecified country" instead of "中国" (2026-12-07), since OASIS
  writes it into the agent's prompt.
- **Content-safety framing:** agents' words are simulated and credited to their handles,
  never to the real person or organisation an agent is modelled on (a report sentence
  presenting a real entity as taking part names its agent's handle instead, or is
  removed when the entity has no agent), and a note calling a
  tagline fictional is dropped; reports describe a simulation, not a forecast; untrusted
  text (scenario, documents, posts) is marked as data in prompts.
- **Report robustness:** report sections that stop at the token limit are continued. The
  by-simulation report lookup returns the newest report (by creation time), so a report
  generated after a failed one is found.
- **Project lookup:** the project list takes an optional `name` (exact, applied before the
  limit), so a caller finds its own project however many newer ones exist.
- **Ontology deadline:** each ontology LLM call has `ENGINE_LLM_TIMEOUT_SECONDS` (default 180)
  and no SDK retries, and the whole request keeps to `ENGINE_ONTOLOGY_DEADLINE_SECONDS`
  (default 540) from its start; a timed-out request fails its project with a clear error.
  Both are wall-clock limits: a call ends within the smaller of its limit and the time
  left even while the provider keeps sending bytes, and under gunicorn the request's start
  is when the server queued it, so time spent waiting for a free thread counts
  (`app/utils/llm_deadline.py`, `app/utils/request_clock.py`, `app/gunicorn_worker.py`).
- **Provider quota errors:** an LLM or graph provider answer that means the account is out
  of quota or credit (`app/utils/provider_quota.py`; plain rate limits and timeouts are not)
  is never retried or replaced by a fallback. Failed tasks, simulations, run states and
  error responses then carry `error_code` (`LLM_QUOTA` / `GRAPH_QUOTA`), and the simulation
  subprocess ends its run on an LLM quota error instead of continuing without any agent
  able to act.
- **No product name in prompts:** the report agent's prompt text and the generated ontology
  code's docstring name no product, so none can surface in a report; the notes marking
  those prompt changes as fork changes are code comments.
- **Opening posts logged once:** the run loop logs the opening posts as round 0 from the
  platform database and reads the later rounds from after them, so they are no longer logged
  a second time in the first active round; the report's post list keeps one copy of each
  opening post across platforms.
- **No method talk in reports:** the report writer is shown posts by simulated time, not by
  round or platform, and no counts of posts, facts or graph statistics; the outline and
  section prompts tell it never to name tools, searches, samples, counts or rounds.
- **Defaults:** English is the default locale; the Zep ingestion timeout is configurable.
- **Dockerfile and WSGI:** `Dockerfile.engine` builds an API-only production image (gunicorn,
  non-root user, no `.env` files, logs or tests in the image); `backend/wsgi.py` and
  `backend/gunicorn.conf.py` added; `torch` pinned to the CPU-only index on Linux.
- **Tooling:** tests for the changes above, and Ruff with bug-finding rules only.
- **Notices:** a `NOTICE` file names the upstream project, the OASIS and CAMEL notice and
  the licences of the locked Python dependencies.
