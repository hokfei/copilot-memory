// Self-consistency tests for the memory extension.
// Uses a throwaway DB file so real memories are never touched.
import { rmSync } from "node:fs";
import { join } from "node:path";
import { extRoot } from "../lib/paths.mjs";
// NOTE: overScopeCap is intentionally NOT in this static import list.
// Importing a not-yet-existing named ESM export throws at load time and
// would crash the whole suite; the cap blocks below import it dynamically
// and typeof-guard it so a missing export is FAIL lines, not a crash.
import {
  openDb,
  insertMemory,
  insertVector,
  upsertMemory,
  setPinned,
  normalizeText,
  normalizeScope,
  isValidScope,
  memoryIdFor,
  getMemory,
  getVector,
  deleteMemory,
  listMemories,
  getAllVectors,
  countMemories,
  countScopeMemories,
  DEFAULT_SCOPE_CAP,
} from "../lib/store.mjs";
import { searchMemories, dimsMismatch, MAX_LIMIT } from "../lib/search.mjs";
import { scoreChunk, prepareImportItems } from "./backfill.mjs";
import { embedQuery, embedDocuments } from "../lib/embed.mjs";

process.chdir(extRoot);

const failures = [];
function check(name, cond, detail = "") {
  if (cond) console.log(`PASS ${name}`);
  else {
    console.log(`FAIL ${name} ${detail}`);
    failures.push(name);
  }
}

const testDb = join(extRoot, ".test-memory.db");
rmSync(testDb, { force: true });
const db = openDb(testDb);
try {
  check("fresh db is empty", countMemories(db) === 0);

  // Near-duplicate similarity (pure token math, no model needed).
  // NOTE: idf is measured over the candidate set, so single-candidate toy
  // cases underweight shared words; realistic tests use multi-row sets with
  // shared boilerplate, exactly how the remember path calls it.
  {
    const { tokenize, findNearDuplicate, SIMILARITY_THRESHOLD } = await import("../lib/similarity.mjs");
    check("tokenize filters short words", JSON.stringify(tokenize("We run Postgres 14 in prod!")) === JSON.stringify(["postgres", "prod"]));
    check("identical texts score 1", findNearDuplicate("we run postgres in prod", [{ id: "a", text: "we run postgres in prod" }]).score === 1);
    check("disjoint texts score null", findNearDuplicate("penguins huddle in winter", [{ id: "a", text: "we run postgres in prod" }]) === null);
    const boilerplate = [
      { id: "a", text: "production postgres database runs version fourteen with nightly backups" },
      { id: "b", text: "production postgres database stores weekly reports for analytics" },
      { id: "c", text: "production postgres database cleans temp tables every sunday" },
    ];
    const para = findNearDuplicate("production postgres database runs version fourteen with weekly backups", boilerplate);
    check("close paraphrase picks right row", para !== null && para.id === "a", `got=${para ? para.id + "@" + para.score.toFixed(3) : "none"}`);
    const contra = findNearDuplicate(
      "production deploy runs every Tuesday morning with full backup",
      [
        { id: "a", text: "production deploy runs every Thursday morning with full backup" },
        { id: "b", text: "production deploy validates config before starting services" },
        { id: "c", text: "production deploy notifies the team after finishing migrations" },
      ]
    );
    check("contradiction supersedes", contra !== null && contra.id === "a" && contra.score >= SIMILARITY_THRESHOLD, `got=${contra ? contra.id + "@" + contra.score.toFixed(3) : "none"}`);
    const swallow = findNearDuplicate("postgres prod", [
      { id: "a", text: "postgres prod windows scheduled task nightly backup rotation policy quarterly review" },
    ]);
    check("short fact not swallowed by long one", swallow === null, `score=${swallow ? swallow.score.toFixed(3) : "none"}`);
    check("empty query is null", findNearDuplicate("a an of", [{ id: "a", text: "we run postgres in prod" }]) === null);
    check("no candidates is null", findNearDuplicate("we run postgres in prod", []) === null);
  }

  // Miner core: reader, parser, full gate (pure, no model).
  {
    const { readCheckpoints, parseExtraction, minerGate, extractionPrompt, EXTRACTION_EXAMPLES } =
      await import("../lib/miner.mjs");
    check("reader handles missing store", readCheckpoints("C:/no/such/store.db").length === 0);
    const { DatabaseSync: DB } = await import("node:sqlite");
    const { join: joinP } = await import("node:path");
    const fxDb = joinP(extRoot, ".test-checkpoints.db");
    rmSync(fxDb, { force: true });
    {
      const fx = new DB(fxDb);
      fx.exec("CREATE TABLE checkpoints (id INTEGER PRIMARY KEY, session_id TEXT, checkpoint_number INTEGER, title TEXT, overview TEXT, history TEXT, work_done TEXT, technical_details TEXT, important_files TEXT, next_steps TEXT, created_at TEXT)");
      fx.prepare("INSERT INTO checkpoints (session_id, checkpoint_number, title, overview, history, work_done, technical_details) VALUES (?,?,?,?,?,?,?)").run("s1", 1, "t", "ov", "hi", "wd", "td");
      fx.prepare("INSERT INTO checkpoints (session_id, checkpoint_number, title, overview, history, work_done, technical_details) VALUES (?,?,?,?,?,?,?)").run("s1", 2, "t2", "", "", "only work", "");
      fx.close();
    }
    const cps = readCheckpoints(fxDb);
    check("reader returns checkpoints oldest-first", cps.length === 2 && cps[0].number === 1 && cps[1].text === "only work");
    rmSync(fxDb, { force: true });
    const good = parseExtraction('[{"text": "Production deploys run on Thursdays", "confidence": 0.9, "tags": ["workflow"]}]');
    check("parser accepts valid array", good.candidates.length === 1 && good.errors.length === 0 && good.candidates[0].confidence === 0.9);
    check("parser rejects prose", parseExtraction("no json here").errors.length === 1);
    check("parser flags missing text", parseExtraction("[{}]").errors.length === 1);
    const prompt = extractionPrompt("some checkpoint");
    check("prompt embeds good examples", EXTRACTION_EXAMPLES.every((e) => prompt.includes(e)));
    const gate = (t, c = 0.9, d = "") => minerGate({ text: t, detail: d, confidence: c }, prompt);
    check("gate passes durable fact", gate("Production incidents page the on-call engineer within five minutes") === null);
    check("gate rejects short", gate("Too short") !== null);
    check("gate rejects long", gate("x".repeat(201)) !== null);
    check("gate rejects low confidence", gate("Production deploys run on Thursdays with a staging gate", 0.5) !== null);
    check("gate rejects missing confidence", minerGate({ text: "Production deploys run on Thursdays with a staging gate" }, prompt) !== null);
    check("gate rejects secret", gate("The deploy api key is sk-live-123 for production use") !== null);
    check("gate rejects transient status", gate("The migration to pnpm is complete and shipped yesterday") !== null);
    check("gate rejects in-progress", gate("We are currently implementing the new deploy pipeline") !== null);
    check("gate rejects branch talk", gate("The fix is on branch feat/deploy-pipeline for review") !== null);
    check("gate rejects narrative", gate("We worked on the deploy pipeline and fixed several bugs") !== null);
    check("gate rejects dangling subject", gate("The project uses pnpm for package management tasks") !== null);
    check("gate rejects prompt echo", gate(EXTRACTION_EXAMPLES[0]) !== null);
  }

  // Preload: repo resolution, selection order, budget honesty (no model).
  {
    const { resolveRepo, repoScope, selectPreloadRows, renderPreload, buildPreload, joinWithFallback, MAX_INJECT_CHARS } =
      await import("../lib/preload.mjs");
    const { mkdtempSync, mkdirSync, writeFileSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join: joinP, basename: baseP } = await import("node:path");
    const root = mkdtempSync(joinP(tmpdir(), "preload-"));
    mkdirSync(joinP(root, ".git"));
    writeFileSync(joinP(root, ".git", "config"), '[remote "origin"]\n\turl = git@github.com:hokfei/copilot-memory.git\n');
    mkdirSync(joinP(root, "sub", "dir"), { recursive: true });
    check("resolveRepo finds repo from subdir", resolveRepo(joinP(root, "sub", "dir")).repo === "hokfei/copilot-memory");
    mkdirSync(joinP(root, ".git", "worktrees", "wt"), { recursive: true });
    const wt = mkdtempSync(joinP(tmpdir(), "preload-wt-"));
    writeFileSync(joinP(wt, ".git"), `gitdir: ${joinP(root, ".git", "worktrees", "wt")}\n`);
    check("resolveRepo follows worktree gitdir", resolveRepo(wt).repo === "hokfei/copilot-memory");
    const plain = mkdtempSync(joinP(tmpdir(), "preload-plain-"));
    check("resolveRepo falls back to basename", resolveRepo(plain).repo === baseP(plain));
    check("repoScope lowercases", repoScope("HokFei/Copilot-Memory") === "project:hokfei/copilot-memory");

    const scope = repoScope("hokfei/copilot-memory");
    const p0 = upsertMemory(db, { text: "preload ordinary global standing fact", scope: "global", tags: [] });
    const p1 = upsertMemory(db, { text: "preload pinned global standing truth", scope: "global", tags: [] });
    setPinned(db, p1.id, true);
    const p2 = upsertMemory(db, { text: "preload repo standing fact recorded", scope, tags: [], detail: "recorded for reasons" });
    const p3 = upsertMemory(db, { text: "the old script was replaced with polymer clay", scope, tags: [] });
    const p4 = upsertMemory(db, { text: "the old pipeline was migrated to new runners", scope: "global", tags: [] });
    setPinned(db, p4.id, true);
    const sel = selectPreloadRows(db, scope).map((r) => r.id);
    check("pinned first, repo before global", JSON.stringify(sel.slice(0, 4)) === JSON.stringify([p4.id, p1.id, p2.id, p0.id]), `order=${sel.slice(0, 4)}`);
    check("event excluded unless pinned", !sel.includes(p3.id) && sel.includes(p4.id));
    const full = buildPreload(db, "hokfei/copilot-memory");
    check("full preload fits budget", full.text !== null && full.text.length <= MAX_INJECT_CHARS, `chars=${full.text ? full.text.length : "null"}`);
    check("preload marks detail rows", full.text.includes(" (+)"));
    check("preload leads with background disclaimer", full.text.startsWith("Persistent context recalled"));
    const all = selectPreloadRows(db, scope);
    const tight = buildPreload(db, "hokfei/copilot-memory", 550);
    check("tight budget still fits exactly", tight.text !== null && tight.text.length <= 550, `chars=${tight.text ? tight.text.length : "null"}`);
    check("tight budget accounts every row", tight.injected + tight.withheld === all.length, `injected=${tight.injected} withheld=${tight.withheld} total=${all.length}`);
    const rr = renderPreload("x", [{ text: "x".repeat(200), detail: "" }], [{ text: "ok", detail: "" }], 500);
    check(
      "long fact skipped, shorter behind still picked",
      rr.text !== null && rr.injected === 1 && rr.withheld === 1 && rr.text.includes("- ok") && !rr.text.includes("xxxx")
    );
    const hookCalls = [];
    const fellBack = await joinWithFallback(
      async (cfg) => {
        hookCalls.push(!!cfg.hooks);
        if (cfg.hooks) throw new Error("Hook processor is not configured for this host");
        return "session";
      },
      { tools: [] },
      { onSessionStart: async () => {} }
    );
    check("hook-processor error falls back to tools-only", fellBack === "session" && JSON.stringify(hookCalls) === "[true,false]");
    const t0 = Date.now();
    let tries = 0;
    const retried = await joinWithFallback(
      async () => {
        tries++;
        if (tries === 1) throw new Error("socket hang up");
        return "s2";
      },
      {},
      {}
    );
    check("transient failure retried", retried === "s2" && tries === 2 && Date.now() - t0 >= 900);
    let threw = null;
    try {
      await joinWithFallback(async () => { throw new Error("permanent boom"); }, {}, {});
    } catch (e) {
      threw = e;
    }
    check("non-transient error rethrown", threw !== null && threw.message === "permanent boom");
    const none = buildPreload(db, "hokfei/copilot-memory", 10);
    check("impossible budget returns null", none.text === null && none.injected === 0);
    for (const r of [p0, p1, p2, p3, p4]) deleteMemory(db, r.id);
  }
  {
    const { classifyKind, looksSecret, looksLikeSecretValue, headlineTooLong, HEADLINE_CAP } = await import("../lib/quality.mjs");
    check("classifies standing truth as state", classifyKind("I prefer TypeScript with strict mode") === "state");
    check("classifies past change as event (was fixed)", classifyKind("The retry bug was fixed in the deploy script") === "event");
    check("classifies past change as event (has been)", classifyKind("The pipeline has been validated end to end") === "event");
    check("classifies past change as event (now returns)", classifyKind("The endpoint now returns JSON errors") === "event");
    check("classifies past change as event (have switched)", classifyKind("We have switched to pnpm") === "event");
    check("self-report does not override structure", classifyKind("STATE FACT: the deploy was migrated to Docker") === "event");
    check("rejects api key", looksSecret("the api key for staging is sk-abc123") === true);
    check("rejects password", looksSecret("my password for the deploy user is hunter2") === true);
    check("rejects bearer token", looksSecret("use bearer abc.def.ghi for auth") === true);
    check("rejects credential connection string", looksSecret("postgres://admin:s3cret@db:5432/app") === true);
    check("rejects PEM block", looksSecret("key: -----BEGIN RSA PRIVATE KEY----- ...") === true);
    check("allows endpoint docs", looksSecret("the api endpoint uses REST conventions") === false);
    check("allows plural token prose", looksSecret("we use OAuth tokens for CI") === false);
    // Manual remember guard: refuse secret VALUES, not words about secrets.
    // Guarded with typeof so a missing export is FAIL lines, not a suite
    // crash; every value check requires the function to exist.
    check("secret-value rejects sk- api key value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the api key for staging is sk-abc123") === true);
    check("secret-value rejects password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("my password for the deploy user is hunter2") === true);
    check("secret-value rejects bearer value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("use bearer abc.def.ghi for auth") === true);
    check("secret-value rejects credentialed connection string", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("postgres://admin:s3cret@db:5432/app") === true);
    check("secret-value rejects PEM block", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("key: -----BEGIN RSA PRIVATE KEY----- ...") === true);
    check("secret-value rejects deploy token mixed value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the deploy token: Ab3dEf7h9K") === true);
    check("secret-value rejects AWS AKIA key", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("aws access key AKIAIOSFODNN7EXAMPLE in config") === true);
    check("secret-value rejects ghp_ token", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("github token ghp_1234abcdEFGH leaked in chat") === true);
    check("secret-value allows design token prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The design system stores each colour as a design token") === false);
    check("secret-value allows password reset prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Password reset emails are sent by the notifications service") === false);
    check("secret-value allows api key storage prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The API key is stored in the system keychain") === false);
    // Documented known gap: a plain-word password value is not caught.
    check("secret-value allows plain-word password (known gap)", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("my password is swordfish") === false);
    check("secret-value allows password policy prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the password policy is 90 days") === false);
    check("secret-value allows OAuth tokens prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("we use OAuth tokens for CI") === false);
    // v2 intended behavior (pinned ahead of the redesign; several are red on v1):
    // every clause/candidate is judged on its own, underscore-compound and
    // adjacent values count, and metadata values (TTL/algorithm/version/
    // expiry/hash names) stay allowed.
    check("secret-value v2 rejects later clause after benign password candidate", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Password rotation is quarterly. The staging api key is Ab3dEf7h9K") === true);
    check("secret-value v2 rejects DATABASE_PASSWORD= value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("DATABASE_PASSWORD=hunter2") === true);
    check("secret-value v2 rejects session_token is mixed value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("session_token is Ab3dEf7h9K2x") === true);
    check("secret-value v2 rejects stripe secret sk_live_ value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("stripe secret sk_live_51H7ab") === true);
    check("secret-value v2 rejects bare JWT", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart123456") === true);
    check("secret-value v2 rejects adjacent deploy token value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("deploy token Ab3dEf7h9K") === true);
    check("secret-value v2 rejects digits-only password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the db password is 482913") === true);
    check("secret-value v2 rejects long single-class password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password: correcthorsebatterystaple") === true);
    check("secret-value v2 rejects bearer token JWT", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the bearer token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc") === true);
    check("secret-value v2 rejects long-gap password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password for the production deploy service account is hunter2") === true);
    check("secret-value v2 rejects passphrase value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("passphrase: Tr7kP9wQ2mZx") === true);
    check("secret-value v2 rejects password was value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password was hunter2x") === true);
    check("secret-value v2 rejects credentials admin:hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("credentials: admin:hunter2x") === true);
    check("secret-value v2 allows password hashing algorithm prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The password hashing algorithm is argon2id") === false);
    check("secret-value v2 allows Token TTL prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Token TTL is 24h") === false);
    check("secret-value v2 allows token lifespan prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token lifespan is 3600s") === false);
    check("secret-value v2 allows API key version prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The API key version is v3") === false);
    check("secret-value v2 allows password expiry prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password expiry is 90days") === false);
    check("secret-value v2 allows design token value prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The design token is color-primary-500") === false);
    check("secret-value v2 allows bearer short-lived access tokens prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("we use bearer short-lived access tokens") === false);
    check("secret-value v2 allows Secret rotation prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Secret rotation: 30d") === false);
    check("secret-value v2 allows password hash algorithm prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the password hash is sha256") === false);
    check("secret-value rejects sessionToken camelCase value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("sessionToken is hunter2x") === true);
    check("secret-value rejects databasePassword camelCase value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("databasePassword: hunter2") === true);
    check("secret-value rejects secretKey camelCase value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("secretKey=hunter2x") === true);
    check("secret-value rejects bearer header value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("bearer header hunter2x") === true);
    check("secret-value rejects credentials are value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the credentials are hunter2x") === true);
    check("secret-value rejects password dash value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password - hunter2x") === true);
    check("secret-value rejects password sha-like mixed value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is sha256x9zz") === true);
    check("secret-value rejects password hyphenated mixed value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is ab-cd-123456") === true);
    check("secret-value allows token count prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count is 1234567") === false);
    check("secret-value allows key metric prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the key metric is 1234567") === false);
    check("secret-value allows bearer scheme.example prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the bearer scheme.example is documented") === false);
    check("secret-value allows short-mixed password (documented gap)", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is a1b2c") === false);
    check("secret-value rejects password-hunter2x slug value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password-hunter2x") === true);
    check("secret-value rejects token_Ab3dEf7h9K underscore value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token_Ab3dEf7h9K") === true);
    check("secret-value rejects password is set to hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is set to hunter2x") === true);
    check("secret-value rejects password is currently hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is currently hunter2x") === true);
    check("secret-value rejects api key is stored as Ab3dEf7h9K value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("api key is stored as Ab3dEf7h9K") === true);
    check("secret-value rejects token is 1234567 digits-only value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token is 1234567") === true);
    check("secret-value allows pinned item count prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the pinned item count is 12345") === false);
    check("secret-value allows free shipping threshold prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("free shipping threshold is 5000") === false);
    check("secret-value allows design token blue-500 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("design token is blue-500") === false);
    check("secret-value allows password hash sha-256 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the password hash is sha-256") === false);
    check("secret-value allows bearer short-lived-access-tokens prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("bearer short-lived-access-tokens are used") === false);
    check("secret-value rejects apikey colon mixed value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("apikey: Ab3dEf7h9K") === true);
    check("secret-value rejects sessiontoken lowercase compound value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("sessiontoken is hunter2x") === true);
    check("secret-value rejects DB_PASS underscore value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("DB_PASS=hunter2x") === true);
    check("secret-value rejects Authorization header mixed value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Authorization: Ab3dEf7h9K2x") === true);
    check("secret-value rejects parenthesised password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("(password) is hunter2x") === true);
    check("secret-value rejects password slash value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password/hunter2x") === true);
    check("secret-value rejects secret slash-prefixed value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("secret is /hunter2x") === true);
    check("secret-value rejects value before staging password core", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("hunter2x is the staging password") === true);
    check("secret-value rejects password spaced mixed value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is Ab3d Ef7h 9K2x") === true);
    check("secret-value rejects ASIA temporary AWS key value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("use ASIAIOSFODNN7EXAMPLE for the deploy") === true);
    check("secret-value rejects credentialed host value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("admin:hunter2x@db.example.com") === true);
    check("secret-value allows Password reset OAuth2 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Password reset flows use OAuth2 for sign-in") === false);
    check("secret-value allows Key 2024 priorities prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Key 2024 priorities are performance, reliability, and documentation") === false);
    check("secret-value allows Pin 2024 roadmap prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Pin the 2024 roadmap items for the next planning cycle") === false);
    check("secret-value allows api key quota digits prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("api key quota is 1234567") === false);
    check("secret-value allows count of tokens digits prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the count of tokens is 1234567") === false);
    check("secret-value allows password hash sha3-256 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the password hash is sha3-256") === false);
    check("secret-value allows password hash blake2b-512 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the password hash is blake2b-512") === false);
    check("secret-value allows design token blue-12345 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("design token is blue-12345") === false);
    check("secret-value rejects refreshtoken is hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("refreshtoken is hunter2x") === true);
    check("secret-value rejects apikeys hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("apikeys hunter2x") === true);
    check("secret-value rejects password1 hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password1 hunter2x") === true);
    check("secret-value rejects authorisation: hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("authorisation: hunter2x") === true);
    check("secret-value rejects password#hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password#hunter2x") === true);
    check("secret-value rejects password em dash hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password—hunter2x") === true);
    check("secret-value rejects password ... the value is hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password ... the value is hunter2x") === true);
    check("secret-value rejects passcode is hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("passcode is hunter2x") === true);
    check("secret-value rejects password is HunterTwo500 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is HunterTwo500") === true);
    check("secret-value allows hunter2x. The password policy is strict prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("hunter2x. The password policy is strict") === false);
    check("secret-value allows The password. Hunter2x is a username in the log prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The password. Hunter2x is a username in the log") === false);
    check("secret-value allows email:alice@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("email:alice@example.com is the contact") === false);
    check("secret-value rejects hunter2x-password slug value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("hunter2x-password") === true);
    check("secret-value rejects digits before password core value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("482913 is the password") === true);
    check("secret-value rejects abc.def.ghi before bearer token core value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("abc.def.ghi is the bearer token") === true);
    check("secret-value rejects refreshtokens are hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("refreshtokens are hunter2x") === true);
    check("secret-value rejects dbpass is blue-123456 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("dbpass is blue-123456") === true);
    check("secret-value rejects hunter2x is the staging prod password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("hunter2x is the staging prod password") === true);
    check("secret-value allows email:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("email:alice123@example.com is the contact") === false);
    check("secret-value allows monkey ate bananas prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the monkey ate 123456 bananas at the zoo") === false);
    check("secret-value allows compass club members prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the compass club has 123456 members") === false);
    check("secret-value rejects password is spaced digits value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is 48 29 13") === true);
    check("secret-value rejects spaced digits before password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("48 29 13 is the password") === true);
    check("secret-value rejects passwordhunter2x compound value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("passwordhunter2x") === true);
    check("secret-value rejects hunter2xpassword compound value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("hunter2xpassword") === true);
    check("secret-value rejects tokenhunter2x compound value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("tokenhunter2x") === true);
    check("secret-value rejects password482913 compound value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password482913") === true);
    check("secret-value allows monkeys ate bananas prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the monkeys ate 123456 bananas") === false);
    check("secret-value allows Email:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Email:alice123@example.com is the contact") === false);
    check("secret-value allows contact:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("contact:alice123@example.com is the contact") === false);
    check("secret-value allows token count is currently prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count is currently 1234567") === false);
    check("secret-value allows 482913 is the token count prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("482913 is the token count") === false);
    check("secret-value rejects mypasswordhunter2 compound value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("mypasswordhunter2") === true);
    check("secret-value rejects thetokenhunter2x compound value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("thetokenhunter2x") === true);
    check("secret-value rejects password48 29 13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password48 29 13") === true);
    check("secret-value rejects 48 29 13password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("48 29 13password") === true);
    check("secret-value rejects password is 48.29.13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is 48.29.13") === true);
    check("secret-value rejects password is 48_29_13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is 48_29_13") === true);
    check("secret-value rejects The count is five. Password is 482913 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The count is five. Password is 482913") === true);
    check("secret-value rejects email:admin:hunter2x@db.example.com value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("email:admin:hunter2x@db.example.com") === true);
    check("secret-value allows (Email:alice123@example.com) is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("(Email:alice123@example.com) is the contact") === false);
    check("secret-value allows token count was reported as being 1234567 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count was reported as being 1234567") === false);
    check("secret-value allows 482913 is the token of values currently counted prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("482913 is the token of values currently counted") === false);
    check("secret-value allows **password.** hunter2x is a username prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("**password.** hunter2x is a username") === false);
    check("secret-value rejects token48-29-13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token48-29-13") === true);
    check("secret-value rejects 48-29-13token value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("48-29-13token") === true);
    check("secret-value rejects x48-29-13password value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("x48-29-13password") === true);
    check("secret-value rejects >admin:hunter2x@db.example.com value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue(">admin:hunter2x@db.example.com") === true);
    check("secret-value allows 482913 is the token-count of values prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("482913 is the token-count of values") === false);
    check("secret-value allows reply_to:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("reply_to:alice123@example.com is the contact") === false);
    check("secret-value allows ~~password.~~ hunter2x is a username prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("~~password.~~ hunter2x is a username") === false);
    check("secret-value rejects token48-x29-13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token48-x29-13") === true);
    check("secret-value rejects 48-29-x13token value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("48-29-x13token") === true);
    check("secret-value rejects note -ops:Hunter2x@db.example.com value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("note -ops:Hunter2x@db.example.com") === true);
    check("secret-value rejects The count is five.password 482913 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The count is five.password 482913") === true);
    check("secret-value allows note )alice@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("note )alice@example.com is the contact") === false);
    check("secret-value rejects 48-token29-13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("48-token29-13") === true);
    check("secret-value rejects token48 x29 13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token48 x29 13") === true);
    check("secret-value rejects }admin:hunter2x@db.example.com value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("}admin:hunter2x@db.example.com") === true);
    check("secret-value rejects The count is five..password 482913 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The count is five..password 482913") === true);
    check("secret-value allows token-blue-12345 is the design swatch prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token-blue-12345 is the design swatch") === false);
    check("secret-value allows replyto:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("replyto:alice123@example.com is the contact") === false);
    check("secret-value allows emailaddress:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("emailaddress:alice123@example.com is the contact") === false);
    check("secret-value allows 482913 is the count-token of values prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("482913 is the count-token of values") === false);
    check("secret-value rejects 48token29-13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("48token29-13") === true);
    check("secret-value rejects 48 token29 13 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("48 token29 13") === true);
    check("secret-value rejects token48 29x1 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token48 29x1") === true);
    check("secret-value rejects emailadmin:hunter2x@db.example.com value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("emailadmin:hunter2x@db.example.com") === true);
    check("secret-value rejects mailbox:hunter2x@db.example.com value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("mailbox:hunter2x@db.example.com") === true);
    check("secret-value allows work.email2:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("work.email2:alice123@example.com is the contact") === false);
    check("secret-value allows a2 alice123 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("a2 alice123") === false);
    check("secret-value allows text2 alice123 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("text2 alice123") === false);
    check("secret-value rejects token48-29x13 is the note value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token48-29x13 is the note") === true);
    check("secret-value rejects 48 token29 xyz13 is the note value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("48 token29 xyz13 is the note") === true);
    check("secret-value rejects toronto:hunter2x@db.example.com value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("toronto:hunter2x@db.example.com") === true);
    check("secret-value rejects auto:hunter2x@db.example.com value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("auto:hunter2x@db.example.com") === true);
    check("secret-value allows myemail2:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("myemail2:alice123@example.com is the contact") === false);
    check("secret-value allows work+email2:alice123@example.com is the contact prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("work+email2:alice123@example.com is the contact") === false);
    check("secret-value allows Token TTL 24hglobal prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Token TTL is 24hglobal") === false);
    check("secret-value allows password expiry 90daysglobal prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password expiry is 90daysglobal") === false);
    check("secret-value allows API key version v3global prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The API key version is v3global") === false);
    check("secret-value rejects token count is hunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count is hunter2x") === true);
    check("secret-value rejects password expiry is hunter2d value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password expiry is hunter2d") === true);
    check("secret-value rejects token count is hunter2s value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count is hunter2s") === true);
    check("secret-value allows password expiry 90days outagessworkflowglobal prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password expiry is 90days outagessworkflowglobal") === false);
    check("secret-value rejects token count is count2hunter-x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count is count2hunter-x") === true);
    check("secret-value rejects token expiry is 482913hunter-x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token expiry is 482913hunter-x") === true);
    check("secret-value rejects API key version is v3hunter-x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("API key version is v3hunter-x") === true);
    check("secret-value allows token count is 5 hunterhunterhunterapp prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count is 5 hunterhunterhunterapp") === false);
    check("secret-value allows token count is abcdefghijklmnopqrstuv prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count is abcdefghijklmnopqrstuv") === false);
    check("secret-value allows The token pipeline handles internationalization prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The token pipeline handles internationalization") === false);
    check("secret-value allows the key 2024-06-01 rotation is planned prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the key 2024-06-01 rotation is planned") === false);
    check("secret-value rejects token count is counthunter2x value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("token count is counthunter2x") === true);
    check("secret-value allows password expiry is 90days 24/7 support confirmed prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password expiry is 90days 24/7 support confirmed") === false);
    check("secret-value allows AsiaPacificRegion deploy prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The AsiaPacificRegion deploy runs on Tuesdays") === false);
    check("secret-value allows access tokens valid for 86400 seconds prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Access tokens are valid for 86400 seconds") === false);
    check("secret-value allows Pin roadmap for project:q3-2024 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Pin the roadmap for project:q3-2024") === false);
    check("secret-value allows Commit 9f3a2c8 token refresh bug prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Commit 9f3a2c8 fixed the token refresh bug") === false);
    check("secret-value allows password 4-digit PIN (documented gap)", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the password is 1234") === false);
    check("secret-value allows client secret 16-char letters-only (documented gap)", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the client secret is AbCdEfGhIjKlMnOp") === false);
    check("secret-value rejects password deadbeefcafe value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("password is deadbeefcafe") === true);
    check("secret-value rejects api key hex value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the api key is a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6") === true);
    check("secret-value allows api key 16-char hex after non-password core (documented gap)", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the api key is a1b2c3d4e5f6a7b8") === false);
    check("secret-value allows token camelCase Word+digits ProdKey2024 (documented gap)", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the token is ProdKey2024") === false);
    check("secret-value allows api key value more than 10 tokens from core hunter2x (documented gap)", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the api key is stored somewhere quite distant from here and the value hunter2x sits far away") === false);
    check("secret-value rejects bearer hostname auth.example.com (documented false-refusal)", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the bearer hostname is auth.example.com") === true);
    check("secret-value rejects Pin 482913 value", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Pin is 482913") === true);
    check("secret-value allows API key stored in 1Password prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The API key is stored in 1Password") === false);
    check("secret-value allows auth service node22 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Our auth service runs on node22") === false);
    check("secret-value allows bypass cache 1Password assets prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("We bypass the cache for 1Password assets") === false);
    check("secret-value allows key rotation 2024-06-01 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("The key rotation is scheduled for 2024-06-01") === false);
    check("secret-value allows Owner alice.smith billing prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("Owner:alice.smith@example.com handles billing") === false);
    check("secret-value allows SK-2024-0042 ticket closed prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the SK-2024-0042 ticket is closed") === false);
    check("secret-value allows key vault name kv-prod-001 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the key vault name is kv-prod-001") === false);
    check("secret-value allows key vault kv-prod-eus2-001 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the key vault is kv-prod-eus2-001") === false);
    check("secret-value allows key rotation completed Q1 2024 prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the key rotation was completed in Q1 2024") === false);
    check("secret-value allows auth middleware 5-minute clock skew prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the auth middleware allows 5-minute clock skew") === false);
    check("secret-value allows deploy key rotated 90-day cycle prose", typeof looksLikeSecretValue === "function" && looksLikeSecretValue("the deploy key is rotated every 90-day cycle") === false);
    // Strict bulk filter unchanged: words about secrets still rejected (miner/backfill/mine).
    check("strict looksSecret still rejects design token prose", looksSecret("The design system stores each colour as a design token") === true);
    check("headline cap boundary", HEADLINE_CAP === 300 && headlineTooLong("x".repeat(300)) === false);
    check("headline over cap", headlineTooLong("x".repeat(301)) === true);
  }
  {
    const q = new Float32Array([1, 0, 0]);
    check("dims match returns null", dimsMismatch([{ vector: new Float32Array([0, 1, 0]) }], q) === null);
    check("dims mismatch returns message", typeof dimsMismatch([{ vector: new Float32Array([0, 1]) }], q) === "string");
    check("missing vector returns message", typeof dimsMismatch([{ vector: null }], q) === "string");
    const pad = (s) => s + " padding".repeat(20);
    check("skips api key chunk", scoreChunk(pad("the api key for staging is abc123, remember this decision")) === -1);
    check("skips password chunk", scoreChunk(pad("my password for the deploy user was rotated, note that")) === -1);
    check("skips private key chunk", scoreChunk(pad("here is the key -----BEGIN RSA PRIVATE KEY----- ...")) === -1);
    check("skips connection string chunk", scoreChunk(pad("the connection string for prod db, keep in mind")) === -1);
    check("scores legit decision chunk", scoreChunk(pad("we decided to use TypeScript strict mode, remember this convention")) >= 2);
    check("keeps endpoint docs", scoreChunk(pad("the api endpoint uses REST conventions, note that we chose JSON")) >= 1);
    check("global scope valid", isValidScope(normalizeScope("global")) === true);
    check("project scope valid", isValidScope(normalizeScope("project:webapp")) === true);
    check("empty project name invalid", isValidScope(normalizeScope("project:")) === false);
    check("blank project name invalid", isValidScope(normalizeScope("project:  ")) === false);
    check("bare scope invalid", isValidScope(normalizeScope("10")) === false);
    const prep = prepareImportItems([
      { text: "  legit memory ", scope: "project:webapp", tags: ["a", "", 7, " b "], source_session: "s1" },
      { text: "bad scope", scope: "10" },
      { text: "   " },
      null,
    ]);
    check("import keeps valid", prep.staged.length === 1 && prep.staged[0].text === "legit memory");
    check("import normalizes scope", prep.staged[0].scope === "project:webapp");
    check("import filters tags", JSON.stringify(prep.staged[0].tags) === JSON.stringify(["a", "b"]));
    check("import counts skipped", prep.skipped === 3, `skipped=${prep.skipped}`);
  }

  const fixtures = [
    { text: "I prefer TypeScript with strict null checks for all new projects", scope: "global", tags: ["preference"] },
    { text: "The deployment pipeline uses GitHub Actions with a staging gate", scope: "project:webapp", tags: ["workflow"] },
    { text: "Emperor penguins huddle together to survive Antarctic winters", scope: "global", tags: [] },
  ];
  const vecs = await embedDocuments(fixtures.map((f) => f.text));
  check("embed dims consistent", vecs.every((v) => v.length === vecs[0].length), `${vecs.map((v) => v.length)}`);
  const ids = fixtures.map((f, i) => {
    const id = insertMemory(db, f);
    insertVector(db, id, vecs[i]);
    return id;
  });
  check("inserted 3 memories", countMemories(db) === 3);

  const got = getMemory(db, ids[0]);
  check("get round-trip", got && got.text === fixtures[0].text && got.scope === "global" && got.tags[0] === "preference");

  const listed = listMemories(db, { scope: "project:webapp" });
  check("scope filter", listed.length === 1 && listed[0].id === ids[1], `got=${listed.length}`);
  const tagged = listMemories(db, { tag: "workflow" });
  check("tag filter", tagged.length === 1 && tagged[0].id === ids[1], `got=${tagged.length}`);

  const all = getAllVectors(db);
  check("vectors join", all.length === 3 && all.every((r) => r.vector.length === vecs[0].length));

  const withMeta = all.map((r) => ({ ...getMemory(db, r.id), vector: r.vector }));
  const qv = await embedQuery("TypeScript strict null checks preference");
  const top = searchMemories(withMeta, qv, 3);
  check("search returns results", top.length > 0 && top.length <= 3);
  check(
    "self-consistency: related memory ranks first",
    top.length > 0 && top[0].id === ids[0],
    `top=${top.length ? top[0].id : "none"} want=${ids[0]}`
  );
  const desc = top.every((r, i) => i === 0 || top[i - 1].score >= r.score);
  check("scores descend", desc);

  const capped = searchMemories(withMeta, qv, 999);
  check("limit clamps to max", capped.length <= MAX_LIMIT, `got=${capped.length}`);

  // Delete by id: forgetting by id removes that row.
  check("delete by id", deleteMemory(db, ids[2]) && getMemory(db, ids[2]) === null);
  check("delete unknown id is false", deleteMemory(db, "no-such-id") === false);
  check("count after delete", countMemories(db) === 2);

  // Recall scope filter path: vectors restricted to one scope.
  const scoped = getAllVectors(db, "global").map((r) => ({ ...getMemory(db, r.id), vector: r.vector }));
  check("scoped vector fetch", scoped.length === 1 && scoped[0].id === ids[0], `got=${scoped.length}`);

  // Content-hash dedupe: same text (different case/spacing) refreshes, no duplicate.
  const dupe = upsertMemory(db, {
    text: "  i PREFER typescript WITH strict null checks for all new PROJECTS ",
    scope: "global",
    tags: ["preference"],
  });
  check("dedupe returns same id", dupe.id === ids[0], `got=${dupe.id} want=${ids[0]}`);
  check("dedupe does not duplicate", countMemories(db) === 2, `count=${countMemories(db)}`);
  check(
    "dedupe refreshes text",
    getMemory(db, ids[0]).text.startsWith("i PREFER"),
    getMemory(db, ids[0]).text.slice(0, 40)
  );
  check(
    "id is sha1 of normalized text",
    ids[0] === memoryIdFor(fixtures[0].text) && normalizeText("  A  B ") === "a b"
  );

  // Pinning: setPinned round-trip + relevance score ranks first; pin only breaks ties.
  check("setPinned unknown id is false", setPinned(db, "no-such-id", true) === false);
  check("setPinned works", setPinned(db, ids[1], true) === true);
  check("pinned flag round-trips", getMemory(db, ids[1]).pinned === true);
  // Done-when: 5 pinned orthogonal memories (score 0) must not crowd out
  // 1 unpinned exact match (score 1) for query [1, 0].
  const relevancePool = [
    { id: "pinned-1", text: "pinned-1", scope: "global", tags: [], pinned: true, vector: new Float32Array([0, 1]) },
    { id: "pinned-2", text: "pinned-2", scope: "global", tags: [], pinned: true, vector: new Float32Array([0, 1]) },
    { id: "pinned-3", text: "pinned-3", scope: "global", tags: [], pinned: true, vector: new Float32Array([0, 1]) },
    { id: "pinned-4", text: "pinned-4", scope: "global", tags: [], pinned: true, vector: new Float32Array([0, 1]) },
    { id: "pinned-5", text: "pinned-5", scope: "global", tags: [], pinned: true, vector: new Float32Array([0, 1]) },
    { id: "exact-match", text: "exact-match", scope: "global", tags: [], pinned: false, vector: new Float32Array([1, 0]) },
  ];
  const relevanceQuery = new Float32Array([1, 0]);
  const ranked5 = searchMemories(relevancePool, relevanceQuery, 5);
  check(
    "relevance beats pinned: exact match first at limit 5",
    ranked5.length === 5 && ranked5[0].id === "exact-match" && ranked5[0].pinned === false,
    JSON.stringify(ranked5.map((r) => r.id))
  );
  const ranked1 = searchMemories(relevancePool, relevanceQuery, 1);
  check(
    "relevance beats pinned: only exact match at limit 1",
    ranked1.length === 1 && ranked1[0].id === "exact-match",
    JSON.stringify(ranked1.map((r) => r.id))
  );
  // Tie-break: identical vectors/scores, unpinned listed first so input
  // order alone cannot produce the pinned-first result.
  const tied = searchMemories(
    [
      { id: "tie-unpinned", text: "tie-unpinned", scope: "global", tags: [], pinned: false, vector: new Float32Array([1, 0]) },
      { id: "tie-pinned", text: "tie-pinned", scope: "global", tags: [], pinned: true, vector: new Float32Array([1, 0]) },
    ],
    new Float32Array([1, 0]),
    2
  );
  check(
    "pinned breaks score tie: pinned first on identical score",
    tied.length === 2 && tied[0].id === "tie-pinned" && tied[0].pinned === true && tied[1].id === "tie-unpinned",
    JSON.stringify(tied.map((r) => r.id))
  );

  // Per-scope cap (do-not-silently-delete): overScopeCap only REPORTS how
  // far over the cap a scope is; it must delete nothing — not the oldest
  // unpinned entry, not the pinned keeper. Dynamic import + typeof guard
  // (see top-of-file note) so a missing export is FAIL lines, not a crash;
  // every check below requires the function to exist.
  check("unpin works", setPinned(db, ids[1], false) === true);
  const { overScopeCap: realOverScopeCap } = await import("../lib/store.mjs");
  const capDb = openDb(testDb + ".cap");
  try {
    const mk = (t) => {
      const { id } = upsertMemory(capDb, { text: t, scope: "global", tags: [] });
      insertVector(capDb, id, [1, 0]);
      return id;
    };
    const c1 = mk("cap oldest unpinned entry one");
    const c2 = mk("cap pinned keeper entry two");
    setPinned(capDb, c2, true);
    // Force distinct created_at ordering (ISO strings sort lexicographically).
    capDb.prepare("UPDATE memories SET created_at = ? WHERE id = ?").run("2020-01-01T00:00:00.000Z", c1);
    capDb.prepare("UPDATE memories SET created_at = ? WHERE id = ?").run("2020-01-02T00:00:00.000Z", c2);
    check(
      "overScopeCap under limit is 0 (2 entries, cap 5)",
      typeof realOverScopeCap === "function" && realOverScopeCap(capDb, "global", 5) === 0,
      `typeof overScopeCap=${typeof realOverScopeCap} count=${countScopeMemories(capDb, "global")}`
    );
    const c3 = mk("cap newest unpinned entry three");
    capDb.prepare("UPDATE memories SET created_at = ? WHERE id = ?").run("2020-01-03T00:00:00.000Z", c3);
    check(
      "overScopeCap over limit is 1 (3 entries, cap 2)",
      typeof realOverScopeCap === "function" && realOverScopeCap(capDb, "global", 2) === 1,
      `typeof overScopeCap=${typeof realOverScopeCap} count=${countScopeMemories(capDb, "global")}`
    );
    // Nothing deleted by the calls above: count, oldest, and pinned all
    // remain. typeof-guarded like the checks above, so these cannot pass
    // vacuously on a missing export that never got called.
    check(
      "overScopeCap deletes nothing: scope count still 3",
      typeof realOverScopeCap === "function" && countScopeMemories(capDb, "global") === 3,
      `typeof overScopeCap=${typeof realOverScopeCap} count=${countScopeMemories(capDb, "global")}`
    );
    check("overScopeCap deletes nothing: oldest entry still exists", typeof realOverScopeCap === "function" && getMemory(capDb, c1) !== null);
    check("overScopeCap deletes nothing: pinned entry still exists", typeof realOverScopeCap === "function" && getMemory(capDb, c2) !== null);
    // Superseded rows are audit history, not active entries: marking c1
    // superseded_by c3 (direct SQL, mirroring applySupersession's UPDATE)
    // drops the active count from 3 to the cap of 2, so over is now 0.
    capDb.prepare("UPDATE memories SET superseded_by = ? WHERE id = ?").run(c3, c1);
    check(
      "overScopeCap after supersession is 0 (2 active entries, cap 2)",
      typeof realOverScopeCap === "function" && realOverScopeCap(capDb, "global", 2) === 0,
      `typeof overScopeCap=${typeof realOverScopeCap} count=${countScopeMemories(capDb, "global")}`
    );
  } finally {
    capDb.close();
    rmSync(testDb + ".cap", { force: true });
  }

  // Migration: legacy DB without pinned column gains it via openDb.
  const legacyDb = testDb + ".legacy";
  rmSync(legacyDb, { force: true });
  {
    const { DatabaseSync } = await import("node:sqlite");
    const raw = new DatabaseSync(legacyDb);
    raw.exec(
      "CREATE TABLE memories (id TEXT PRIMARY KEY, text TEXT NOT NULL, scope TEXT NOT NULL DEFAULT 'global', tags TEXT NOT NULL DEFAULT '[]', source_session TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL); CREATE TABLE memory_vectors (id TEXT PRIMARY KEY, vector BLOB NOT NULL);"
    );
    raw.close();
  }
  const migDb = openDb(legacyDb);
  try {
    const { id } = upsertMemory(migDb, { text: "legacy migration probe", scope: "global", tags: [] });
    check("legacy db migrates + upserts", getMemory(migDb, id).pinned === false);
  } finally {
    migDb.close();
    rmSync(legacyDb, { force: true });
  }

  // kind/detail: structural auto-classification, round-trip, migration.
  const { loadScoredMemories: loadKind, dropVectorCache: dropKindCache } = await import("../lib/vectors.mjs");
  const evId = upsertMemory(db, { text: "the old endpoint was replaced with REST", scope: "global", tags: [] }).id;
  check("event auto-classified", getMemory(db, evId).kind === "event");
  check("state auto-classified", getMemory(db, ids[0]).kind === "state");
  const detId = upsertMemory(db, { text: "detail round trip probe", scope: "global", tags: [], detail: "because reasons" }).id;
  check("detail stored", getMemory(db, detId).detail === "because reasons");
  upsertMemory(db, { text: "detail round trip probe", scope: "global", tags: [] });
  check("detail kept on refresh", getMemory(db, detId).detail === "because reasons");
  upsertMemory(db, { text: "detail round trip probe", scope: "global", tags: [], detail: "new reasons" });
  check("detail replaced when given", getMemory(db, detId).detail === "new reasons");
  check("detail defaults empty", getMemory(db, ids[0]).detail === "");
  dropKindCache(testDb);
  const withKind = await loadKind(db, testDb);
  const evRow = withKind.find((m) => m.id === evId);
  check(
    "loader carries kind/detail",
    evRow && evRow.kind === "event" && withKind.find((m) => m.id === detId).detail === "new reasons"
  );
  deleteMemory(db, evId);
  deleteMemory(db, detId);
  dropKindCache(testDb);

  // Migration: original schema (no pinned/kind/detail) gains all three.
  const legacyDb2 = testDb + ".legacy2";
  rmSync(legacyDb2, { force: true });
  {
    const { DatabaseSync } = await import("node:sqlite");
    const raw = new DatabaseSync(legacyDb2);
    raw.exec(
      "CREATE TABLE memories (id TEXT PRIMARY KEY, text TEXT NOT NULL, scope TEXT NOT NULL DEFAULT 'global', tags TEXT NOT NULL DEFAULT '[]', source_session TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL); CREATE TABLE memory_vectors (id TEXT PRIMARY KEY, vector BLOB NOT NULL);"
    );
    raw.close();
  }
  const migDb2 = openDb(legacyDb2);
  try {
    const { id } = upsertMemory(migDb2, { text: "the cache was migrated to disk", scope: "global", tags: [] });
    const m = getMemory(migDb2, id);
    check("original schema migrates kind/detail", m.kind === "event" && m.detail === "" && m.pinned === false);
  } finally {
    migDb2.close();
    rmSync(legacyDb2, { force: true });
  }

  // Supersession: paraphrase retires, pin carries, scope isolates, repeats confirm.
  dropKindCache(testDb);
  const s1 = upsertMemory(db, { text: "production postgres database runs version fourteen with nightly backups", scope: "global", tags: [] });
  insertVector(db, s1.id, [1, 0]);
  check("supersede setup created", s1.created === true);
  const s2 = upsertMemory(db, { text: "production postgres database runs version fourteen with weekly backups", scope: "global", tags: [] });
  insertVector(db, s2.id, [0, 1]);
  const { applySupersession } = await import("../lib/store.mjs");
  const hit = applySupersession(db, s2.id, "production postgres database runs version fourteen with weekly backups", "global");
  check("paraphrase supersedes", hit !== null && hit.supersededId === s1.id, `got=${hit ? hit.supersededId + "@" + hit.score.toFixed(3) : "none"}`);
  check("old row retired with pointer", getMemory(db, s1.id).superseded_by === s2.id);
  check("new row records supersedes", getMemory(db, s2.id).supersedes === s1.id);
  check("retired hidden from list", listMemories(db, {}).every((m) => m.id !== s1.id));
  check("retired hidden from vectors", getAllVectors(db).every((r) => r.id !== s1.id));
  dropKindCache(testDb);
  check("retired hidden from loader", (await loadKind(db, testDb)).every((m) => m.id !== s1.id));
  const s3 = upsertMemory(db, { text: "emperor penguins migrate across antarctic ice shelves yearly", scope: "global", tags: [] });
  insertVector(db, s3.id, [1, 1]);
  check("unrelated does not supersede", applySupersession(db, s3.id, "emperor penguins migrate across antarctic ice shelves yearly", "global") === null);
  // Same text in another scope refreshes the one global-keyed entry (no duplicate);
  // cross-scope paraphrases must match within their own scope only.
  const o1 = upsertMemory(db, { text: "staging postgres database runs version fourteen with nightly backups", scope: "project:other", tags: [] });
  insertVector(db, o1.id, [1, 0]);
  const o2 = upsertMemory(db, { text: "staging postgres database runs version fourteen with weekly backups", scope: "project:other", tags: [] });
  insertVector(db, o2.id, [0, 1]);
  const hitO = applySupersession(db, o2.id, "staging postgres database runs version fourteen with weekly backups", "project:other");
  check("supersession stays within scope", hitO !== null && hitO.supersededId === o1.id, `got=${hitO ? hitO.supersededId : "none"}`);
  check("global rows untouched by other-scope retire", getMemory(db, s2.id).superseded_by === null);
  setPinned(db, s2.id, true);
  const s5 = upsertMemory(db, { text: "production postgres database runs version fourteen with monthly backups", scope: "global", tags: [] });
  insertVector(db, s5.id, [1, 0]);
  const hit2 = applySupersession(db, s5.id, "production postgres database runs version fourteen with monthly backups", "global");
  check("pin carries to superseding row", hit2 !== null && getMemory(db, s5.id).pinned === true, `got=${hit2 ? hit2.supersededId : "none"}`);
  const before = getMemory(db, s5.id).confirmed | 0;
  upsertMemory(db, { text: "production postgres database runs version fourteen with monthly backups", scope: "global", tags: [] });
  check("identical repeat bumps confirmed", (getMemory(db, s5.id).confirmed | 0) === before + 1);
  for (const id of [s1.id, s2.id, s3.id, o1.id, o2.id, s5.id]) deleteMemory(db, id);
  dropKindCache(testDb);

  // Un-retire: re-upserting retired text swaps active to the old row and
  // retires the replacement (single-active, audit preserved).
  {
    const u1 = upsertMemory(db, { text: "production postgres database runs version fourteen with nightly backups", scope: "global", tags: [] });
    insertVector(db, u1.id, [1, 0]);
    const u2 = upsertMemory(db, { text: "production postgres database runs version fourteen with weekly backups", scope: "global", tags: [] });
    insertVector(db, u2.id, [0, 1]);
    const uhit = applySupersession(db, u2.id, "production postgres database runs version fourteen with weekly backups", "global");
    check("un-retire setup retired", uhit !== null && getMemory(db, u1.id).superseded_by === u2.id);
    upsertMemory(db, { text: "production postgres database runs version fourteen with nightly backups", scope: "global", tags: [] });
    check("un-retire clears superseded_by on old row", getMemory(db, u1.id).superseded_by === null);
    check("un-retire retires replacement with pointer to revived", getMemory(db, u2.id).superseded_by === u1.id);
    check("un-retire revived row supersedes replacement", getMemory(db, u1.id).supersedes === u2.id);
    check("un-retire revived row is listed", listMemories(db, {}).some((m) => m.id === u1.id));
    check("un-retire replacement hidden from list", listMemories(db, {}).every((m) => m.id !== u2.id));
    for (const id of [u1.id, u2.id]) deleteMemory(db, id);
    dropKindCache(testDb);
  }

  // Absorb-only merge persistence: drives the real consolidate no-rewrite
  // branch in extension.mjs (updateMemoryMeta + detail/confirmed/created_at)
  // with merge_ids and no merged_text. Test-only seam: the persistence
  // statements are extracted verbatim from extension.mjs source and executed,
  // so this test fails if that branch is deleted or drifts. No model/network.
  {
    const { readFileSync } = await import("node:fs");
    const { updateMemoryMeta } = await import("../lib/store.mjs");
    const extSrc = readFileSync(new URL("../extension.mjs", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    const persistMarker = "updateMemoryMeta(db2, op.keep.id,";
    const persistAt = extSrc.indexOf(persistMarker);
    check("consolidate absorb-only branch present", persistAt !== -1);
    const guardAt = extSrc.indexOf("if (op.text && memoryIdFor(op.text)");
    check("consolidate rewrite guard present", guardAt !== -1 && guardAt < persistAt);
    const elseAt = extSrc.lastIndexOf("} else {", persistAt);
    check("absorb persistence sits in no-rewrite else", elseAt !== -1 && elseAt > guardAt);
    const tailMarker = "op.keep.id\n                );";
    const tailAt = persistAt !== -1 ? extSrc.indexOf(tailMarker, persistAt) : -1;
    check("absorb persistence snippet extracted", tailAt !== -1);
    const absorbSnippet = tailAt !== -1 ? extSrc.slice(persistAt, tailAt + tailMarker.length) : "";
    check(
      "absorb snippet is the real persistence path",
      absorbSnippet.includes("UPDATE memories SET detail = ?, confirmed = ?, created_at = ?")
    );
    const keepId = upsertMemory(db, { text: "absorb keeper standing fact alpha", scope: "global", tags: ["keep-tag"], detail: "keeper detail" }).id;
    const absId = upsertMemory(db, { text: "absorb absorbed standing fact beta", scope: "global", tags: ["abs-tag"], sourceSession: "sess-1", detail: "absorbed detail" }).id;
    setPinned(db, absId, true);
    db.prepare("UPDATE memories SET confirmed = ?, created_at = ? WHERE id = ?").run(2, "2021-05-01T00:00:00.000Z", keepId);
    db.prepare("UPDATE memories SET confirmed = ?, created_at = ? WHERE id = ?").run(3, "2020-01-01T00:00:00.000Z", absId);
    // Simulate consolidate plan validation for an absorb-only merge:
    // merge_ids present, merged_text absent (no rewrite, so no embedding).
    const keepRow = getMemory(db, keepId);
    const absRow = getMemory(db, absId);
    const rowsById = new Map([[keepRow.id, keepRow], [absRow.id, absRow]]);
    const merge = { keep_id: keepId, merge_ids: [absId] };
    const mergeIds = Array.isArray(merge.merge_ids) ? merge.merge_ids : [];
    const absorbed = mergeIds.filter((id) => typeof id === "string" && rowsById.has(id) && id !== merge.keep_id);
    const text = typeof merge.merged_text === "string" ? merge.merged_text.trim() : "";
    check("absorb-only plan has absorbed rows and no rewrite text", absorbed.length === 1 && text === "");
    const keep = rowsById.get(merge.keep_id);
    const tags = [...new Set([...keep.tags, ...absorbed.flatMap((id) => rowsById.get(id)?.tags ?? [])])];
    const absorbedSession = absorbed.map((id) => rowsById.get(id)?.source_session).find(Boolean) ?? null;
    const pin = keep.pinned || absorbed.some((id) => rowsById.get(id)?.pinned);
    const detail = [keep.detail, ...absorbed.map((id) => rowsById.get(id)?.detail)].filter((d) => typeof d === "string" && d.trim()).join("\n\n").slice(0, 2000) || null;
    const confirmed = (keep.confirmed | 0) + absorbed.reduce((n, id) => n + ((rowsById.get(id)?.confirmed | 0) || 0), 0);
    const created_at = [keep.created_at, ...absorbed.map((id) => rowsById.get(id)?.created_at)].filter(Boolean).sort()[0] ?? null;
    const op = { keep, absorbed, text, vec: null, tags, absorbedSession, pin, detail, confirmed, created_at };
    if (tailAt !== -1) {
      const runAbsorbPersist = new Function("db2", "op", "updateMemoryMeta", absorbSnippet);
      runAbsorbPersist(db, op, updateMemoryMeta);
      deleteMemory(db, absId);
    }
    const survivor = getMemory(db, keepId);
    check("absorb keeps union tags", JSON.stringify(survivor.tags) === JSON.stringify(["keep-tag", "abs-tag"]));
    check("absorb carries session", survivor.source_session === "sess-1");
    check("absorb carries pin", survivor.pinned === true);
    check("absorb keeps joined detail", survivor.detail === "keeper detail\n\nabsorbed detail");
    check("absorb sums confirmed", (survivor.confirmed | 0) === 5);
    check("absorb keeps earliest created_at", survivor.created_at === "2020-01-01T00:00:00.000Z");
    deleteMemory(db, keepId);
    dropKindCache(testDb);
  }

  // forget_memory show-first: a query only lists the best 3 matches (with
  // their ids) and deletes nothing; deletion happens only by id, and there
  // is no confirm parameter. Source-snippet checks on the forget_memory
  // block of extension.mjs (from `name: "forget_memory"` to
  // `name: "list_memories"`), following the absorb pattern above. The
  // start/end guards keep the negative checks from passing vacuously on an
  // empty slice. No model/network.
  // Behavioral checks below then EXECUTE the real handler: the handler text
  // is extracted verbatim from the same block, built with new Function and
  // injected dependencies (fresh throwaway db per call, stubbed loader/embed,
  // real search/dims/store helpers), mirroring the absorb snippet pattern.
  {
    const { readFileSync } = await import("node:fs");
    const extSrc = readFileSync(new URL("../extension.mjs", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    const forgetAt = extSrc.indexOf('name: "forget_memory"');
    check("forget_memory block present", forgetAt !== -1);
    const listAt = forgetAt !== -1 ? extSrc.indexOf('name: "list_memories"', forgetAt) : -1;
    check("forget_memory block ends before list_memories", listAt > forgetAt);
    const forgetBlock = forgetAt !== -1 && listAt !== -1 ? extSrc.slice(forgetAt, listAt) : "";
    check("forget_memory block has no confirm parameter definition", !forgetBlock.includes("confirm: {"));
    check("forget_memory block has no args.confirm reference", !forgetBlock.includes("args.confirm"));
    check("forget_memory block calls searchMemories(..., 3)", /searchMemories\([^)]*,\s*3\s*\)/.test(forgetBlock));
    check("forget_memory block contains exactly one deleteMemory( call", forgetBlock.split("deleteMemory(").length - 1 === 1);
    check("forget_memory block deletes by deleteMemory(db, id)", forgetBlock.includes("deleteMemory(db, id)"));
    check("forget_memory block has if (id) branch", forgetBlock.indexOf("if (id)") >= 0);
    check("forget_memory block deletes by id inside if (id) branch", forgetBlock.indexOf("deleteMemory(db, id)") > forgetBlock.indexOf("if (id)"));
    check("forget_memory block deletes by id before query handling", forgetBlock.indexOf("deleteMemory(db, id)") < forgetBlock.indexOf("const query"));
    check("forget_memory block has no DELETE FROM", !forgetBlock.includes("DELETE FROM"));

    // Extract by brace-matching from a marker's opening brace, respecting
    // strings/comments/template interpolations. Guards below must fail
    // loudly if the markers move. Used for both the handler
    // (`async (args) => {...}`) and production formatMemory.
    const extractByBraceMatch = (src, marker) => {
      const start = src.indexOf(marker);
      if (start === -1) return "";
      let depth = 0;
      let mode = "code";
      const tplStack = [];
      for (let i = start; i < src.length; i++) {
        const c = src[i];
        const n = src[i + 1] ?? "";
        if (mode === "code") {
          if (c === "'") mode = "single";
          else if (c === '"') mode = "double";
          else if (c === "`") mode = "template";
          else if (c === "/" && n === "/") { mode = "line"; i++; }
          else if (c === "/" && n === "*") { mode = "blockComment"; i++; }
          else if (c === "{") depth++;
          else if (c === "}") {
            depth--;
            if (tplStack.length > 0 && depth < tplStack[tplStack.length - 1]) { tplStack.pop(); mode = "template"; }
            else if (depth === 0) return src.slice(start, i + 1);
          }
        } else if (mode === "single") {
          if (c === "\\") i++;
          else if (c === "'") mode = "code";
        } else if (mode === "double") {
          if (c === "\\") i++;
          else if (c === '"') mode = "code";
        } else if (mode === "template") {
          if (c === "\\") i++;
          else if (c === "`") mode = "code";
          else if (c === "$" && n === "{") { depth++; tplStack.push(depth); mode = "code"; i++; }
        } else if (mode === "line") {
          if (c === "\n") mode = "code";
        } else if (mode === "blockComment") {
          if (c === "*" && n === "/") { mode = "code"; i++; }
        }
      }
      return "";
    };
    const handlerText = extractByBraceMatch(forgetBlock, "async (args) => {");
    check("forget handler snippet extracted (async (args))", handlerText.includes("async (args)"), `len=${handlerText.length}`);
    check("forget handler snippet contains deleteMemory", handlerText.includes("deleteMemory"));

    // Extract the REAL production formatMemory from extension.mjs (pure:
    // uses only its argument) with the same brace-matching scanner, and
    // build it with new Function to inject into the handler below. Loud
    // guards: never fall back to a stub silently if the marker moves or
    // the built formatter does not render the probe id. A probe failure
    // is recorded by check() (suite fails) while execution still uses the
    // real formatter, so reply-contains-id checks below also fail loudly.
    const formatMemoryText = extractByBraceMatch(extSrc, "function formatMemory(m) {");
    check("forget handler production formatMemory extracted", formatMemoryText.includes("function formatMemory"), `len=${formatMemoryText.length}`);
    let productionFormatMemory = null;
    let probeRendered = "";
    let probeError = "";
    try {
      productionFormatMemory = new Function(`${formatMemoryText}\nreturn formatMemory;`)();
      probeRendered = productionFormatMemory({ id: "probe-id", text: "probe text", scope: "global", tags: [], pinned: false, kind: "fact", confirmed: 1, detail: "" });
    } catch (err) {
      probeError = err && err.message ? err.message : String(err);
    }
    check("forget handler production formatMemory renders probe id", probeRendered.includes("(probe-id)"), `rendered=${JSON.stringify(probeRendered)} error=${probeError}`);

    const forgetDbPath = join(extRoot, ".test-forget-behavioral.db");
    for (const p of [forgetDbPath, forgetDbPath + "-wal", forgetDbPath + "-shm"]) rmSync(p, { force: true });
    try {
      if (!handlerText.includes("async (args)") || !handlerText.includes("deleteMemory") || typeof productionFormatMemory !== "function") {
        // Extraction/probe-build guards above already failed; record an
        // explicit failure so this can never pass vacuously (or via a
        // silent stub) if the handler/formatMemory markers move.
        check("forget handler behavioral execution", false, "handler/formatMemory extraction or build failed; markers moved");
      } else {
        // Scores for the stubbed query vector [1, 0, 0]: alpha 1, beta 0.5,
        // gamma 0, delta -1 (below gamma, so the handler's limit-3 truncates it).
        const forgetFixtures = [
          { text: "forget behavioral fixture alpha prefers TypeScript strict checks", scope: "global", vector: new Float32Array([1, 0, 0]) },
          { text: "forget behavioral fixture beta deploys on the staging gate", scope: "project:forget-a", vector: new Float32Array([0.5, 0.5, 0]) },
          { text: "forget behavioral fixture gamma penguins huddle in winter", scope: "project:forget-b", vector: new Float32Array([0, 1, 0]) },
          { text: "forget behavioral fixture delta deep sea lanterns glow", scope: "project:forget-c", vector: new Float32Array([-1, 0, 0]) },
        ];
        let forgetIds = [];
        let fixtureMemories = [];
        {
          const seedDb = openDb(forgetDbPath);
          try {
            forgetIds = forgetFixtures.map((f) => { const fid = insertMemory(seedDb, f); insertVector(seedDb, fid, f.vector); return fid; });
            fixtureMemories = forgetIds.map((fid, i) => {
              const r = getMemory(seedDb, fid);
              return { id: r.id, text: r.text, scope: r.scope, tags: r.tags, pinned: r.pinned, kind: r.kind, detail: r.detail, confirmed: r.confirmed, source_session: r.source_session, created_at: r.created_at, updated_at: r.updated_at, vector: forgetFixtures[i].vector };
            });
          } finally { seedDb.close(); }
        }
        const [forgetIdA, forgetIdB, forgetIdC, forgetIdD] = forgetIds;
        check("forget handler fixtures inserted into throwaway db", forgetIds.length === 4, `got=${forgetIds.length}`);
        // Injected openDb ignores the handler's zero-arg call and opens the
        // throwaway file fresh each time (the handler closes its own handle).
        const buildForgetHandler = new Function(
          "openDb", "loadScoredMemories", "memoryDbPath", "embedQuery", "dimsMismatch",
          "searchMemories", "countMemories", "deleteMemory", "formatMemory",
          `return (${handlerText});`
        );
        const forgetHandler = buildForgetHandler(
          () => openDb(forgetDbPath),
          async () => fixtureMemories,
          forgetDbPath,
          async () => new Float32Array([1, 0, 0]),
          dimsMismatch,
          searchMemories,
          countMemories,
          deleteMemory,
          productionFormatMemory
        );
        const reopenCount = () => { const d = openDb(forgetDbPath); try { return countMemories(d); } finally { d.close(); } };
        const reopenGet = (fid) => { const d = openDb(forgetDbPath); try { return getMemory(d, fid); } finally { d.close(); } };

        // (1) Query alone: lists the best 3 matches (alpha, beta, gamma),
        // truncates delta (lowest score), and deletes nothing.
        const replyQuery = await forgetHandler({ query: "forget behavioral fixture" });
        check("forget handler query reply contains alpha, beta and gamma ids", replyQuery.includes(forgetIdA) && replyQuery.includes(forgetIdB) && replyQuery.includes(forgetIdC), `reply=${JSON.stringify(replyQuery)}`);
        check("forget handler query truncates at best 3 (excludes delta)", !replyQuery.includes(forgetIdD), `reply=${JSON.stringify(replyQuery)}`);
        check("forget handler query reply says nothing deleted", replyQuery.includes("nothing deleted") && !replyQuery.includes("Forgot memory"), `reply=${JSON.stringify(replyQuery)}`);
        check("forget handler query leaves countMemories at 4 after reopen", reopenCount() === 4, `count=${reopenCount()}`);

        // (2) Query + confirm:true: confirm is ignored, still deletes nothing.
        const replyConfirm = await forgetHandler({ query: "forget behavioral fixture", confirm: true });
        check("forget handler confirm:true reply contains alpha, beta and gamma ids and excludes delta", replyConfirm.includes(forgetIdA) && replyConfirm.includes(forgetIdB) && replyConfirm.includes(forgetIdC) && !replyConfirm.includes(forgetIdD), `reply=${JSON.stringify(replyConfirm)}`);
        check("forget handler confirm:true reply says nothing deleted", replyConfirm.includes("nothing deleted") && !replyConfirm.includes("Forgot memory"), `reply=${JSON.stringify(replyConfirm)}`);
        check("forget handler confirm:true leaves countMemories at 4 after reopen", reopenCount() === 4, `count=${reopenCount()}`);
        check("forget handler confirm:true reply matches query-alone reply", replyConfirm === replyQuery);

        // (3) By id: deletes exactly that row, the other three remain.
        const replyId = await forgetHandler({ id: forgetIdB });
        check("forget handler id reply is Forgot memory (id)", replyId === `Forgot memory (${forgetIdB}).`, `reply=${JSON.stringify(replyId)}`);
        check("forget handler id deletes exactly that row", reopenGet(forgetIdB) === null);
        check("forget handler id leaves the other 3 rows", reopenCount() === 3 && reopenGet(forgetIdA) !== null && reopenGet(forgetIdC) !== null && reopenGet(forgetIdD) !== null, `count=${reopenCount()}`);

        // (4) Id + query: id wins (gamma by id, not alpha the query top match).
        const replyIdQuery = await forgetHandler({ id: forgetIdC, query: "forget behavioral fixture" });
        check("forget handler id+query reply is Forgot memory (id)", replyIdQuery === `Forgot memory (${forgetIdC}).`, `reply=${JSON.stringify(replyIdQuery)}`);
        check("forget handler id+query deletes by id not by query top", reopenGet(forgetIdC) === null && reopenGet(forgetIdA) !== null && reopenGet(forgetIdD) !== null, `gamma=${reopenGet(forgetIdC) !== null} alpha=${reopenGet(forgetIdA) !== null} delta=${reopenGet(forgetIdD) !== null}`);
        check("forget handler id+query leaves countMemories at 2 after reopen", reopenCount() === 2, `count=${reopenCount()}`);
      }
    } finally {
      for (const p of [forgetDbPath, forgetDbPath + "-wal", forgetDbPath + "-shm"]) rmSync(p, { force: true });
    }
  }

  // remember_memory secret guard: EXECUTE the real handler extracted
  // verbatim from extension.mjs (brace-matched snippet from the
  // remember_memory block, built with new Function and injected deps),
  // mirroring the forget behavioral block above. Injected store helpers
  // are the real ones except openDb, which opens the throwaway db fresh
  // per call (the handler closes its own handle); embedDocuments is
  // stubbed (no model/network). Tags/scope refusal cases are RED on v1
  // (the handler checks only text/detail there). Guards fail loudly if
  // the extraction markers move. Each refusal case uses a DISTINCT
  // benign text so a wrongly accepted insert cannot hide behind content
  // dedupe of the baseline text. Both cap-function names are injected
  // (dynamically imported, typeof-guarded) so the verbatim snippet builds
  // against the handler before and after the enforce->over rename; the
  // cap=2 companion block below pins the new name's behavior. This block
  // keeps the real DEFAULT_SCOPE_CAP (500), far above its row counts.
  {
    const { readFileSync } = await import("node:fs");
    const { looksLikeSecretValue: realLooksLikeSecretValue, headlineTooLong: realHeadlineTooLong, HEADLINE_CAP } =
      await import("../lib/quality.mjs");
    const { enforceScopeCap: realEnforceScopeCap, overScopeCap: realOverScopeCap } =
      await import("../lib/store.mjs");
    const extSrc = readFileSync(new URL("../extension.mjs", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    const rememberAt = extSrc.indexOf('name: "remember_memory"');
    check("remember_memory block present", rememberAt !== -1);
    const recallAt = rememberAt !== -1 ? extSrc.indexOf('name: "recall_memory"', rememberAt) : -1;
    check("remember_memory block ends before recall_memory", recallAt > rememberAt);
    const rememberBlock = rememberAt !== -1 && recallAt !== -1 ? extSrc.slice(rememberAt, recallAt) : "";
    // Same brace-matching extractor as the forget block above.
    const extractByBraceMatch = (src, marker) => {
      const start = src.indexOf(marker);
      if (start === -1) return "";
      let depth = 0;
      let mode = "code";
      const tplStack = [];
      for (let i = start; i < src.length; i++) {
        const c = src[i];
        const n = src[i + 1] ?? "";
        if (mode === "code") {
          if (c === "'") mode = "single";
          else if (c === '"') mode = "double";
          else if (c === "`") mode = "template";
          else if (c === "/" && n === "/") { mode = "line"; i++; }
          else if (c === "/" && n === "*") { mode = "blockComment"; i++; }
          else if (c === "{") depth++;
          else if (c === "}") {
            depth--;
            if (tplStack.length > 0 && depth < tplStack[tplStack.length - 1]) { tplStack.pop(); mode = "template"; }
            else if (depth === 0) return src.slice(start, i + 1);
          }
        } else if (mode === "single") {
          if (c === "\\") i++;
          else if (c === "'") mode = "code";
        } else if (mode === "double") {
          if (c === "\\") i++;
          else if (c === '"') mode = "code";
        } else if (mode === "template") {
          if (c === "\\") i++;
          else if (c === "`") mode = "code";
          else if (c === "$" && n === "{") { depth++; tplStack.push(depth); mode = "code"; i++; }
        } else if (mode === "line") {
          if (c === "\n") mode = "code";
        } else if (mode === "blockComment") {
          if (c === "*" && n === "/") { mode = "code"; i++; }
        }
      }
      return "";
    };
    const rememberHandlerText = extractByBraceMatch(rememberBlock, "async (args) => {");
    check("remember handler snippet extracted (async (args))", rememberHandlerText.includes("async (args)"), `len=${rememberHandlerText.length}`);
    check(
      "remember handler snippet is the secret-guard/upsert path",
      rememberHandlerText.includes("looksLikeSecretValue") && rememberHandlerText.includes("upsertMemory"),
      `len=${rememberHandlerText.length}`
    );

    const rememberSecretDbPath = join(extRoot, ".test-remember-secret.db");
    for (const p of [rememberSecretDbPath, rememberSecretDbPath + "-wal", rememberSecretDbPath + "-shm"]) rmSync(p, { force: true });
    try {
      let rememberHandler = null;
      if (!rememberHandlerText.includes("async (args)") || !rememberHandlerText.includes("looksLikeSecretValue") || !rememberHandlerText.includes("upsertMemory")) {
        // Snippet guards above already failed; record an explicit failure
        // so this can never pass vacuously if the handler markers move.
        check("remember handler behavioral execution", false, "handler snippet extraction failed; markers moved");
      } else {
        let buildError = "";
        try {
          const buildRememberHandler = new Function(
            "openDb", "upsertMemory", "insertVector", "getMemory", "applySupersession",
            "enforceScopeCap", "overScopeCap", "normalizeScope", "isValidScope", "countScopeMemories",
            "embedDocuments", "looksLikeSecretValue", "headlineTooLong",
            "HEADLINE_CAP", "DEFAULT_SCOPE_CAP",
            `return (${rememberHandlerText});`
          );
          rememberHandler = buildRememberHandler(
            () => openDb(rememberSecretDbPath),
            upsertMemory,
            insertVector,
            getMemory,
            applySupersession,
            typeof realEnforceScopeCap === "function" ? realEnforceScopeCap : undefined,
            typeof realOverScopeCap === "function" ? realOverScopeCap : undefined,
            normalizeScope,
            isValidScope,
            typeof countScopeMemories === "function" ? countScopeMemories : undefined,
            async () => [new Float32Array([1, 0, 0])],
            realLooksLikeSecretValue,
            realHeadlineTooLong,
            HEADLINE_CAP,
            DEFAULT_SCOPE_CAP
          );
        } catch (err) {
          buildError = err && err.message ? err.message : String(err);
        }
        check("remember handler built from extracted snippet", typeof rememberHandler === "function", `error=${buildError}`);
      }
      if (typeof rememberHandler === "function") {
        const reopenCount = () => { const d = openDb(rememberSecretDbPath); try { return countMemories(d); } finally { d.close(); } };
        // A throwing handler surfaces as a __THREW__ reply (FAIL below)
        // instead of crashing the suite before cleanup/reporting.
        const callRemember = async (args) => {
          try { return await rememberHandler(args); }
          catch (err) { return `__THREW__: ${err && err.message ? err.message : String(err)}`; }
        };

        // (1) Benign text only: accepted and stored exactly once.
        const replyBenign = await callRemember({ text: "the deployment pipeline uses a staging gate before production releases" });
        check("remember handler benign text reply starts Remembered", replyBenign.startsWith("Remembered"), `reply=${JSON.stringify(replyBenign)}`);
        check("remember handler benign text count becomes 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (2) Secret value in the headline text: refused, nothing stored.
        const replySecretText = await callRemember({ text: "the staging api key is sk-abc123456789" });
        check("remember handler secret sk- text reply starts Refused:", replySecretText.startsWith("Refused:"), `reply=${JSON.stringify(replySecretText)}`);
        check("remember handler secret sk- text count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (3) Benign text with a secret value in detail: refused.
        const replySecretDetail = await callRemember({
          text: "the team prefers concise status updates in the weekly operations digest",
          detail: "my password is hunter2x",
        });
        check("remember handler secret detail reply starts Refused:", replySecretDetail.startsWith("Refused:"), `reply=${JSON.stringify(replySecretDetail)}`);
        check("remember handler secret detail count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (4) Benign text with a secret value in tags: refused (red on v1).
        const replySecretTags = await callRemember({
          text: "the analytics dashboard refreshes warehouse summaries every morning",
          tags: ["sk-abc123456789"],
        });
        check("remember handler secret tag reply starts Refused:", replySecretTags.startsWith("Refused:"), `reply=${JSON.stringify(replySecretTags)}`);
        check("remember handler secret tag count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (5) Benign text with a secret value in scope: refused (red on v1).
        const replySecretScope = await callRemember({
          text: "the support handbook documents escalation contacts for regional outages",
          scope: "project:sk-abc123456789",
        });
        check("remember handler secret scope reply starts Refused:", replySecretScope.startsWith("Refused:"), `reply=${JSON.stringify(replySecretScope)}`);
        check("remember handler secret scope count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (6) Benign text with the secret split across tags: refused (red on v1).
        const replySecretSplitTags = await callRemember({
          text: "the weekly changelog highlights customer-requested improvements and bug fixes",
          tags: ["password is", "hunter2x"],
        });
        check("remember handler secret split across tags reply starts Refused:", replySecretSplitTags.startsWith("Refused:"), `reply=${JSON.stringify(replySecretSplitTags)}`);
        check("remember handler secret split across tags count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (7) Secret core in text, secret value only in detail: refused (red on v1).
        const replySecretCoreInTextDetail = await callRemember({
          text: "the staging deployment password is",
          detail: "hunter2x",
        });
        check("remember handler secret core-in-text detail reply starts Refused:", replySecretCoreInTextDetail.startsWith("Refused:"), `reply=${JSON.stringify(replySecretCoreInTextDetail)}`);
        check("remember handler secret core-in-text detail count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (8) Secret value split across text/detail boundary at letter/digit split: refused.
        const replySecretSplitTextDetail = await callRemember({
          text: "the staging password is hunter",
          detail: "2x for staging",
        });
        check("remember handler secret split across text/detail reply starts Refused:", replySecretSplitTextDetail.startsWith("Refused:"), `reply=${JSON.stringify(replySecretSplitTextDetail)}`);
        check("remember handler secret split across text/detail count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (9) Secret value split across text/detail fields, resolved by concatenation: refused.
        const replySecretSplitValueAcrossFields = await callRemember({
          text: "the value starts hunter",
          detail: "2x is the password",
        });
        check("remember handler secret split value across text/detail reply starts Refused:", replySecretSplitValueAcrossFields.startsWith("Refused:"), `reply=${JSON.stringify(replySecretSplitValueAcrossFields)}`);
        check("remember handler secret split value across text/detail count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (10) Secret value split across text/scope boundary: refused.
        const replySecretSplitTextScope = await callRemember({
          text: "the staging password is hunter",
          scope: "project:2x",
        });
        check("remember handler secret split across text/scope reply starts Refused:", replySecretSplitTextScope.startsWith("Refused:"), `reply=${JSON.stringify(replySecretSplitTextScope)}`);
        check("remember handler secret split across text/scope count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (11) Secret value split across text/scope boundary at period: refused.
        const replySecretSplitTextScopePeriod = await callRemember({
          text: "the staging password is hunter.",
          scope: "project:2x",
        });
        check("remember handler secret split across text/scope period reply starts Refused:", replySecretSplitTextScopePeriod.startsWith("Refused:"), `reply=${JSON.stringify(replySecretSplitTextScopePeriod)}`);
        check("remember handler secret split across text/scope period count stays 1", reopenCount() === 1, `count=${reopenCount()}`);

        // (12) Sentence boundary after strikethrough terminator in text; the
        // value-looking word in detail is a different sentence: accepted.
        const replyStrikethroughBoundary = await callRemember({
          text: "~~password.~~",
          detail: "hunter2x is a username",
        });
        check("remember handler strikethrough sentence boundary reply starts Remembered", replyStrikethroughBoundary.startsWith("Remembered"), `reply=${JSON.stringify(replyStrikethroughBoundary)}`);
        check("remember handler strikethrough sentence boundary count becomes 2", reopenCount() === 2, `count=${reopenCount()}`);

        // (13) Digit-ending innocent text alone (default global scope, no
        // detail/tags): the handler's joined/glued field checks must not
        // refuse it — "token count" is a measure, not a secret value.
        const replyTokenCountInnocent = await callRemember({ text: "the token count is 1234567" });
        check("remember handler digit-ending token count reply starts Remembered", replyTokenCountInnocent.startsWith("Remembered"), `reply=${JSON.stringify(replyTokenCountInnocent)}`);
        check("remember handler digit-ending token count count becomes 3", reopenCount() === 3, `count=${reopenCount()}`);

        // (14) Token TTL text alone (default global scope, no detail/tags):
        // the handler's joined/glued field checks must not refuse it — TTL
        // is a measure, not a secret value.
        const replyTokenTTLInnocent = await callRemember({ text: "Token TTL is 24h" });
        check("remember handler Token TTL 24h reply starts Remembered", replyTokenTTLInnocent.startsWith("Remembered"), `reply=${JSON.stringify(replyTokenTTLInnocent)}`);
        check("remember handler Token TTL 24h count becomes 4", reopenCount() === 4, `count=${reopenCount()}`);

        // (15) Password expiry text with a benign detail: the handler's
        // joined/glued field checks must not refuse it — expiry is a
        // measure, and the detail carries no secret value.
        const replyPasswordExpiryWithDetail = await callRemember({
          text: "password expiry is 90days",
          detail: "users report outages",
        });
        check("remember handler password expiry with benign detail reply starts Remembered", replyPasswordExpiryWithDetail.startsWith("Remembered"), `reply=${JSON.stringify(replyPasswordExpiryWithDetail)}`);
        check("remember handler password expiry with benign detail count becomes 5", reopenCount() === 5, `count=${reopenCount()}`);

        // (16) Password expiry text with a benign detail and tag (default
        // global scope): the handler's joined/glued field checks must not
        // refuse it — expiry is a measure, and the detail/tags carry no
        // secret value. Same headline text as (15), so the text-keyed
        // dedupe refreshes that entry: the acceptance signal is the
        // non-refusal "Confirmed existing memory" reply (a Refused: reply
        // would fail this), and the count stays 5 with no duplicate.
        const replyPasswordExpiryWithTag = await callRemember({
          text: "password expiry is 90days",
          detail: "users report outages",
          tags: ["workflow"],
        });
        check("remember handler password expiry with benign detail and tag reply starts Confirmed existing memory", replyPasswordExpiryWithTag.startsWith("Confirmed existing memory"), `reply=${JSON.stringify(replyPasswordExpiryWithTag)}`);
        check("remember handler password expiry with benign detail and tag count stays 5", reopenCount() === 5, `count=${reopenCount()}`);

        // (17) Idle session timeout text with a benign detail (default
        // global scope): the handler's joined/glued field checks must not
        // refuse it — a timeout is a measure, and the detail carries no
        // secret value. Acceptance intent: the digit-leading detail
        // ("24/7 support confirmed") after the letter-ending text
        // ("90days") must not manufacture a value-looking token. Distinct
        // headline text from (15)/(16) so exact-text dedupe does not turn
        // this into a "Confirmed existing memory" refresh: the reply is
        // Remembered. Unlike the previous "session expiry" wording, this
        // text shares no expiry token with (15), so it does not rely on
        // IDF-driven near-duplicate supersession of that row: no
        // supersession, and the active count rises by 1 (5 -> 6).
        const replySessionExpiryWithDetail = await callRemember({
          text: "the idle session timeout is 90days",
          detail: "24/7 support confirmed",
        });
        check("remember handler session expiry with benign detail reply starts Remembered", replySessionExpiryWithDetail.startsWith("Remembered"), `reply=${JSON.stringify(replySessionExpiryWithDetail)}`);
        check("remember handler session expiry with benign detail count becomes 6", reopenCount() === 6, `count=${reopenCount()}`);

        // (18) Session TTL text with a benign tag and project scope: the
        // handler's joined/glued field checks must not refuse it — TTL is
        // a measure, and the tag/scope carry no secret value. Distinct
        // headline text and a scope with no prior rows, so no exact-text
        // dedupe refresh and no same-scope supersession: the reply is
        // Remembered and the active count rises by 1 (6 -> 7).
        const replySessionTTLWithTagScope = await callRemember({
          text: "the session TTL is 24h",
          tags: ["workflow"],
          scope: "project:my-app",
        });
        check("remember handler session TTL with benign tag and scope reply starts Remembered", replySessionTTLWithTagScope.startsWith("Remembered"), `reply=${JSON.stringify(replySessionTTLWithTagScope)}`);
        check("remember handler session TTL with benign tag and scope count becomes 7", reopenCount() === 7, `count=${reopenCount()}`);

        // (19) Digit-starting detail after letter-ending text (default
        // global scope): the handler's joined/glued field checks must not
        // manufacture a refusal by gluing the letter-ending headline
        // ("requires") to the digit-starting detail ("90 days rotation")
        // into a value-looking token — that is a rotation period, not a
        // secret value. Distinct headline text, so exact-text dedupe does
        // not turn this into a "Confirmed existing memory" refresh: the
        // reply is Remembered and the active count rises by 1 (7 -> 8).
        const replyPasswordPolicyDigitDetail = await callRemember({
          text: "the password policy requires",
          detail: "90 days rotation",
        });
        check("remember handler password policy digit-starting detail reply starts Remembered", replyPasswordPolicyDigitDetail.startsWith("Remembered"), `reply=${JSON.stringify(replyPasswordPolicyDigitDetail)}`);
        check("remember handler password policy digit-starting detail count becomes 8", reopenCount() === 8, `count=${reopenCount()}`);

        // (20) API-key headline text with a benign project scope: the
        // handler's joined/glued field checks must not refuse it — the
        // headline names a secret core with no value, and the scope name
        // itself ("project:q3-2024") carries no secret value and must not
        // trigger refusal via glue. Distinct headline text and a scope
        // with no prior rows, so no exact-text dedupe refresh and no
        // same-scope supersession: the reply is Remembered and the active
        // count rises by 1 (8 -> 9).
        const replyStagingApiKeyWithScope = await callRemember({
          text: "The staging API key",
          scope: "project:q3-2024",
        });
        check("remember handler staging API key with project scope reply starts Remembered", replyStagingApiKeyWithScope.startsWith("Remembered"), `reply=${JSON.stringify(replyStagingApiKeyWithScope)}`);
        check("remember handler staging API key with project scope count becomes 9", reopenCount() === 9, `count=${reopenCount()}`);
      }
    } finally {
      for (const p of [rememberSecretDbPath, rememberSecretDbPath + "-wal", rememberSecretDbPath + "-shm"]) rmSync(p, { force: true });
    }
  }

  // remember_memory over-cap warning (do-not-silently-delete): EXECUTE
  // the real handler extracted verbatim (mirroring the secret-guard block
  // above), but with DEFAULT_SCOPE_CAP injected as the literal 2 instead
  // of the real 500, so the 3rd global entry crosses the cap. At/under
  // cap: plain Remembered reply, no warning. Over cap: reply mentions
  // the cap and suggests consolidate_memories, and NOTHING is deleted
  // (reopened count stays 3). overScopeCap is dynamically imported and
  // typeof-guarded (undefined when missing) so checks FAIL, not crash;
  // enforceScopeCap is deliberately not injected here.
  {
    const { readFileSync } = await import("node:fs");
    const { looksLikeSecretValue: realLooksLikeSecretValue, headlineTooLong: realHeadlineTooLong, HEADLINE_CAP } =
      await import("../lib/quality.mjs");
    const storeNamespace = await import("../lib/store.mjs");
    const { overScopeCap: realOverScopeCap, applySupersession: realApplySupersession } = storeNamespace;
    const extSrc = readFileSync(new URL("../extension.mjs", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    const storeSrc = readFileSync(new URL("../lib/store.mjs", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    // Source checks, forget-block style: presence guards first so the
    // negative check cannot pass vacuously on an empty/wrong slice.
    check("store source read for cap source checks", storeSrc.includes("export function countScopeMemories"));
    check("extension source read for cap source checks", extSrc.includes('name: "remember_memory"'));
    check("store module surface does not export enforceScopeCap", !("enforceScopeCap" in storeNamespace) === true);
    const rememberAt = extSrc.indexOf('name: "remember_memory"');
    const recallAt = rememberAt !== -1 ? extSrc.indexOf('name: "recall_memory"', rememberAt) : -1;
    const rememberBlock = rememberAt !== -1 && recallAt > rememberAt ? extSrc.slice(rememberAt, recallAt) : "";
    check("extension remember block contains overScopeCap(db, scope", rememberBlock.includes("overScopeCap(db, scope"));
    const mineSrc = readFileSync(new URL("./mine.mjs", import.meta.url), "utf8").replace(/\r\n/g, "\n");
    const importStagedAt = mineSrc.indexOf("export async function importStaged");
    const runImportAt = importStagedAt !== -1 ? mineSrc.indexOf("async function runImport", importStagedAt) : -1;
    check("importStaged warns over soft cap: mine source contains export async function importStaged", importStagedAt !== -1);
    check("importStaged warns over soft cap: mine source contains async function runImport after importStaged", runImportAt > importStagedAt);
    const importStagedBlock = importStagedAt !== -1 && runImportAt > importStagedAt ? mineSrc.slice(importStagedAt, runImportAt) : "";
    check("importStaged warns over soft cap via overScopeCap(db, scope, DEFAULT_SCOPE_CAP)", importStagedBlock.includes("overScopeCap(db, scope, DEFAULT_SCOPE_CAP)"), `len=${importStagedBlock.length}`);
    check("importStaged warns over soft cap only when over > 0", importStagedBlock.includes("over > 0"), `len=${importStagedBlock.length}`);
    check("importStaged warns over soft cap for normalizeScope(it.scope scopes", importStagedBlock.includes("normalizeScope(it.scope"), `len=${importStagedBlock.length}`);
    check("importStaged warns over soft cap via console.warn", importStagedBlock.includes("console.warn"), `len=${importStagedBlock.length}`);
    check("importStaged warns over soft cap text contains soft cap", importStagedBlock.includes("soft cap"), `len=${importStagedBlock.length}`);
    // Same brace-matching extractor as the forget/secret blocks above.
    const extractByBraceMatch = (src, marker) => {
      const start = src.indexOf(marker);
      if (start === -1) return "";
      let depth = 0;
      let mode = "code";
      const tplStack = [];
      for (let i = start; i < src.length; i++) {
        const c = src[i];
        const n = src[i + 1] ?? "";
        if (mode === "code") {
          if (c === "'") mode = "single";
          else if (c === '"') mode = "double";
          else if (c === "`") mode = "template";
          else if (c === "/" && n === "/") { mode = "line"; i++; }
          else if (c === "/" && n === "*") { mode = "blockComment"; i++; }
          else if (c === "{") depth++;
          else if (c === "}") {
            depth--;
            if (tplStack.length > 0 && depth < tplStack[tplStack.length - 1]) { tplStack.pop(); mode = "template"; }
            else if (depth === 0) return src.slice(start, i + 1);
          }
        } else if (mode === "single") {
          if (c === "\\") i++;
          else if (c === "'") mode = "code";
        } else if (mode === "double") {
          if (c === "\\") i++;
          else if (c === '"') mode = "code";
        } else if (mode === "template") {
          if (c === "\\") i++;
          else if (c === "`") mode = "code";
          else if (c === "$" && n === "{") { depth++; tplStack.push(depth); mode = "code"; i++; }
        } else if (mode === "line") {
          if (c === "\n") mode = "code";
        } else if (mode === "blockComment") {
          if (c === "*" && n === "/") { mode = "code"; i++; }
        }
      }
      return "";
    };
    const capHandlerText = extractByBraceMatch(rememberBlock, "async (args) => {");
    check("remember cap handler snippet extracted (async (args))", capHandlerText.includes("async (args)"), `len=${capHandlerText.length}`);
    check(
      "remember cap handler snippet is the secret-guard/upsert path",
      capHandlerText.includes("looksLikeSecretValue") && capHandlerText.includes("upsertMemory"),
      `len=${capHandlerText.length}`
    );

    const rememberCapDbPath = join(extRoot, ".test-remember-cap.db");
    for (const p of [rememberCapDbPath, rememberCapDbPath + "-wal", rememberCapDbPath + "-shm"]) rmSync(p, { force: true });
    try {
      let capHandler = null;
      if (!capHandlerText.includes("async (args)") || !capHandlerText.includes("looksLikeSecretValue") || !capHandlerText.includes("upsertMemory")) {
        // Snippet guards above already failed; record an explicit failure
        // so this can never pass vacuously if the handler markers move.
        check("remember cap handler behavioral execution", false, "handler snippet extraction failed; markers moved");
      } else {
        let buildError = "";
        try {
          const buildCapHandler = new Function(
            "openDb", "upsertMemory", "insertVector", "getMemory", "applySupersession",
            "overScopeCap", "normalizeScope", "isValidScope", "countScopeMemories",
            "embedDocuments", "looksLikeSecretValue", "headlineTooLong",
            "HEADLINE_CAP", "DEFAULT_SCOPE_CAP",
            `return (${capHandlerText});`
          );
          capHandler = buildCapHandler(
            () => openDb(rememberCapDbPath),
            upsertMemory,
            insertVector,
            getMemory,
            realApplySupersession,
            typeof realOverScopeCap === "function" ? realOverScopeCap : undefined,
            normalizeScope,
            isValidScope,
            typeof countScopeMemories === "function" ? countScopeMemories : undefined,
            async () => [new Float32Array([1, 0, 0])],
            realLooksLikeSecretValue,
            realHeadlineTooLong,
            HEADLINE_CAP,
            2
          );
        } catch (err) {
          buildError = err && err.message ? err.message : String(err);
        }
        check("remember cap handler built from extracted snippet", typeof capHandler === "function", `error=${buildError}`);
      }
      if (typeof capHandler === "function") {
        const reopenCapCount = () => { const d = openDb(rememberCapDbPath); try { return countMemories(d); } finally { d.close(); } };
        // A throwing handler surfaces as a __THREW__ reply (FAIL below)
        // instead of crashing the suite before cleanup/reporting.
        const callCapRemember = async (args) => {
          try { return await capHandler(args); }
          catch (err) { return `__THREW__: ${err && err.message ? err.message : String(err)}`; }
        };

        // Three distinct benign facts in global scope (disjoint vocabularies:
        // no exact-text dedupe, no near-duplicate supersession). Cap is 2:
        // entries 1-2 are at/under cap, entry 3 is 1 over.
        const replyCap1 = await callCapRemember({ text: "the workshop bicycles are stored beside the loading dock", scope: "global" });
        check(
          "remember cap handler first reply starts Remembered with no cap warning",
          replyCap1.startsWith("Remembered") && !replyCap1.includes("cap") && !replyCap1.includes("consolidate_memories"),
          `reply=${JSON.stringify(replyCap1)}`
        );
        const replyCap2 = await callCapRemember({ text: "the quarterly procurement budget travels through review boards", scope: "global" });
        check(
          "remember cap handler second reply starts Remembered with no cap warning",
          replyCap2.startsWith("Remembered") && !replyCap2.includes("cap") && !replyCap2.includes("consolidate_memories"),
          `reply=${JSON.stringify(replyCap2)}`
        );
        const replyCap3 = await callCapRemember({ text: "the harbour ferry timetables change during winter storms", scope: "global" });
        check(
          "remember cap handler third reply starts Remembered and mentions cap",
          replyCap3.startsWith("Remembered") && replyCap3.includes("cap"),
          `reply=${JSON.stringify(replyCap3)}`
        );
        check(
          "remember cap handler third reply suggests consolidate_memories",
          replyCap3.includes("consolidate_memories"),
          `reply=${JSON.stringify(replyCap3)}`
        );
        check(
          "remember cap handler deletes nothing: reopened count still 3",
          typeof realOverScopeCap === "function" && reopenCapCount() === 3,
          `typeof overScopeCap=${typeof realOverScopeCap} count=${reopenCapCount()}`
        );
        // Refresh path (!created): re-remembering the first fact's exact
        // text confirms the existing row instead of creating a new one,
        // but the scope is still over cap, so the warning must appear.
        const replyCapRefresh = await callCapRemember({ text: "the workshop bicycles are stored beside the loading dock", scope: "global" });
        check(
          "remember cap handler refresh reply starts Confirmed existing memory",
          replyCapRefresh.startsWith("Confirmed existing memory"),
          `reply=${JSON.stringify(replyCapRefresh)}`
        );
        check(
          "remember cap handler refresh reply suggests consolidate_memories",
          replyCapRefresh.includes("consolidate_memories"),
          `reply=${JSON.stringify(replyCapRefresh)}`
        );
        check(
          "remember cap handler refresh creates no duplicate: reopened count still 3",
          typeof realOverScopeCap === "function" && reopenCapCount() === 3,
          `typeof overScopeCap=${typeof realOverScopeCap} count=${reopenCapCount()}`
        );
      }
    } finally {
      for (const p of [rememberCapDbPath, rememberCapDbPath + "-wal", rememberCapDbPath + "-shm"]) rmSync(p, { force: true });
    }
  }

  // prepareImportItems (backfill): only secret-looking items are skipped; long text is kept.
  {
    const secPrep = prepareImportItems([
      { text: "legit standing preference for testing", scope: "global", tags: [] },
      { text: "the api key for staging is sk-abc123 rotation note", scope: "global" },
      { text: "x".repeat(301), scope: "global" },
    ]);
    check("prepareImportItems stages legit and long text", secPrep.staged.length === 2);
    check("prepareImportItems keeps legit item", secPrep.staged[0] && secPrep.staged[0].text === "legit standing preference for testing");
    check("prepareImportItems keeps long text", secPrep.staged[1] && secPrep.staged[1].text.length === 301);
    check("prepareImportItems counts only secret as skipped", secPrep.skipped === 1, `skipped=${secPrep.skipped}`);
  }

  // importStaged (mine): secret/cap filter runs before any embedding, so an
  // all-gated batch resolves with no model/network touched.
  {
    const { importStaged } = await import("./mine.mjs");
    const gated = await importStaged(
      [
        { text: "the api key for staging is sk-abc123 rotation note", scope: "global", tags: [], confidence: 0.9 },
        { text: "x".repeat(301), scope: "global", tags: [], confidence: 0.9 },
        { text: "miner detail secret probe", scope: "global", tags: [], detail: "my password for the deploy user is hunter2", confidence: 0.9 },
      ],
      0
    );
    check("importStaged secret/cap imports nothing", gated.imported === 0);
    check("importStaged secret/cap counts gated", gated.gated === 3, `gated=${gated.gated}`);
  }

  // WAL + single-JOIN loader: parity, scope filter, cache, invalidation.
  check("journal mode is WAL", db.prepare("PRAGMA journal_mode").get().journal_mode === "wal");
  const { loadScoredMemories, dropVectorCache } = await import("../lib/vectors.mjs");
  dropVectorCache(testDb);
  const loaded = await loadScoredMemories(db, testDb);
  check("loader returns all rows", loaded.length === countMemories(db), `got=${loaded.length}`);
  check(
    "loader vectors decoded",
    loaded.every((m) => m.vector instanceof Float32Array && m.vector.length === vecs[0].length)
  );
  const loadedScoped = await loadScoredMemories(db, testDb, "project:webapp");
  check("loader scope filter", loadedScoped.length === 1 && loadedScoped[0].id === ids[1], `got=${loadedScoped.length}`);
  const parity = getAllVectors(db).map((r) => ({ ...getMemory(db, r.id), vector: r.vector }));
  const byId = new Map(loaded.map((m) => [m.id, m]));
  check(
    "loader parity with per-row path",
    parity.every((p) => {
      const l = byId.get(p.id);
      return (
        l && l.text === p.text && l.scope === p.scope && l.pinned === p.pinned &&
        l.vector.length === p.vector.length && l.vector.every((v, i) => v === p.vector[i])
      );
    })
  );
  const again = await loadScoredMemories(db, testDb);
  check("cache hit returns same rows", again === loaded);
  // Simulate a parallel session's write through a second connection.
  const db2 = openDb(testDb);
  try {
    const { id: nid } = upsertMemory(db2, { text: "parallel session probe entry", scope: "global", tags: [] });
    insertVector(db2, nid, Array.from(vecs[0]));
  } finally {
    db2.close();
  }
  const after = await loadScoredMemories(db, testDb);
  check("cache invalidates on external write", after.length === loaded.length + 1, `got=${after.length}`);
  check("cache refreshes reference", after !== loaded);
  deleteMemory(db, memoryIdFor("parallel session probe entry"));
  dropVectorCache(testDb);
} finally {
  db.close();
  rmSync(testDb, { force: true });
}

if (failures.length > 0) {
  console.log(`\n${failures.length} failing: ${failures.join(", ")}`);
  process.exitCode = 1;
} else {
  console.log("\nall memory tests passed");
}
process.exit(process.exitCode || 0);
