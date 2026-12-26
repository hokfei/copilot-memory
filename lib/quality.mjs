// Structural quality checks for stored facts. Dependency-free so both the
// hot remember path and the offline miner share the exact same rules.
//
// A stored fact is injected into future prompts as background truth; a wrong
// or leaked one is worse than a missing one. Manual remember applies only
// the secret guard plus the headline cap — never block explicit user intent
// on style. The full gate (transient/narrative/dangling) is for mined facts.

export const HEADLINE_CAP = 300;

// A past change rather than a standing truth. Structural ON PURPOSE: an
// override of anything the caller or model self-reports (self-reported
// labels proved unreliable), so there is deliberately no `kind` parameter
// anywhere — classification always runs on the text itself.
const EVENT_RE =
  /\b(has|have|had) been \w+|\b(was|were) (added|changed|updated|validated|removed|fixed|implemented|introduced|created|renamed|migrated|replaced|moved|corrected)\b|\bnow (returns|uses|includes|supports|points|reads|writes|sends|contains)\b|\b(has|have) (changed|moved|switched)\b/i;

export function classifyKind(text) {
  return EVENT_RE.test(text || "") ? "event" : "state";
}

// Secret-looking text must never be stored: memories are long-lived and
// broadly recalled. Covers named secrets, connection strings carrying
// credentials, and PEM private-key blocks.
const SECRET_RES = [
  /\b(password|passwd|secret|api[_ -]?key|token|bearer|private[_ -]?key|credential)\b/i,
  /\b[A-Za-z][A-Za-z0-9+.-]*:\/\/[^/\s]*:[^/\s]*@/,
  /-----BEGIN [A-Z ]*PRIVATE KEY-----/,
];

export function looksSecret(text) {
  const s = text || "";
  return SECRET_RES.some((re) => re.test(s));
}

// Value-based guard for manual remember: refuse an apparent secret VALUE,
// not mere words about secrets ("design token", "password reset emails").
// The strict word filter above stays for bulk extraction (miner/backfill),
// where text is machine-extracted and caution costs nothing. Known gaps: a
// plain-word or multi-word passphrase ("my password is swordfish"), a value
// stated more than ten tokens away from any secret word, word-word-NNN slug
// passphrases after key/token words, bearer hostnames, mixed values under
// 6 chars, 4-digit numeric
// PINs, letters-only values up to 23 chars, Basic-auth base64 tokens, and
// camelCase Word+digits values after key/token words (the design-token
// exemption) are not caught.
const SECRET_VALUE_RES = [
  /\bsk-(?:proj-)?[A-Za-z0-9_-]{4,}/,
  /\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{4,}/,
  /\bgh[pousr]_[A-Za-z0-9]{4,}/i,
  /\bgithub_pat_[A-Za-z0-9_]{4,}/,
  /\b(?:AKIA|ASIA)[0-9A-Z]{8,}/,
  /\bxox[baprs]-[A-Za-z0-9-]{4,}/,
  /\bAIza[0-9A-Za-z_-]{8,}/,
  /\bwhsec_[A-Za-z0-9]{6,}/,
  /\bglpat-[A-Za-z0-9_-]{6,}/,
  /\bnpm_[A-Za-z0-9]{8,}/,
  /\bpypi-[A-Za-z0-9_-]{8,}/,
  /\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*(?![A-Za-z0-9_-])/,
  /-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----/i,
  /\b[A-Za-z][A-Za-z0-9+.-]*:\/\/[^/\s]*:[^/\s]*@/,
];

// Bare user:pass@host authority. A leading contact label (email:, reply-to:,
// ...) with a single colon is a labelled address, not a credential — handled
// in looksLikeSecretValue, which skips matches whose user part is label-ish.
const AUTHORITY_RE =
  /(?<![A-Za-z0-9])(?:[_+.A-Za-z0-9]|-(?<![A-Za-z0-9]))[^\s/:@]*:(?=[^\s/@:]*\d|[^\s/@:]{8,})[^\s/@:]+@[^\s/]+/gi;
const EMAIL_LABEL_SEGMENTS = new Set([
  "email", "mail", "contact", "from", "sender", "reply", "to", "address",
  "owner", "assignee", "cc", "bcc", "team", "oncall", "support", "alerts",
]);

// Token-window matcher: split the text into tokens, split each token into
// segments on _/- and camelCase boundaries, and judge the few tokens after
// every secret-ish segment. Judging a window (not the single next token)
// covers "is set to X", "is currently X", and slug forms (password-hunter2).
const SECRET_CORES = new Set([
  "credential", "password", "passphrase", "passwd", "secret", "bearer", "token", "pwd", "pin", "key",
  "pass", "auth", "authorization", "authorisation", "passcode",
]);
const COMPOUND_SEGMENTS = new Set([
  "apikey", "accesstoken", "authtoken", "privatekey", "sessiontoken", "sessionid",
  "sessionkey", "passkey", "masterkey", "dbpass", "dbpwd",
]);
const MEASURE_WORDS = new Set([
  "count", "ttl", "lifespan", "life", "expiry", "expires", "capacity", "metric", "metrics",
  "limit", "amount", "size", "length", "version", "rate", "threshold", "total", "number",
  "validity", "duration", "period", "window", "timeout", "interval",
  "quota", "quantity", "budget", "volume", "allowance", "counted", "counts", "counting", "counter",
]);
const UNIT_RE =
  /^\d+(?:ms|s|sec|secs|second|seconds|m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|w|week|weeks|px|em|rem|ch|vw|vh|kb|mb|gb|tb|rps|bps|req|requests|chars?|items?|entries|pages?|results?)?$/i;

const NON_SECRET_SEGMENTS = new Set(["monkey", "turkey", "hockey", "donkey", "whiskey", "compass", "bypass"]);

function isSecretSegment(seg) {
  const raw = seg.toLowerCase().replace(/\d+$/, "");
  if (NON_SECRET_SEGMENTS.has(raw)) return false;
  const forms = raw.endsWith("s") ? [raw, raw.slice(0, -1)] : [raw];
  for (const s of forms) {
    if (NON_SECRET_SEGMENTS.has(s)) continue;
    if (SECRET_CORES.has(s) || COMPOUND_SEGMENTS.has(s)) return true;
    for (const core of SECRET_CORES) {
      if (s.startsWith(core) && SECRET_CORES.has(s.slice(core.length))) return true;
      if (core.length >= 6 && s.endsWith(core)) return true;
    }
    for (const core of ["token", "key", "pwd", "pass", "secret", "password", "credential", "passphrase", "bearer"]) {
      if (s.length > core.length && s.endsWith(core)) return true;
    }
  }
  return false;
}

function fusedRemainders(seg) {
  const s = seg.toLowerCase();
  const out = new Set();
  const cores = [...SECRET_CORES, ...COMPOUND_SEGMENTS].sort((a, b) => b.length - a.length);
  for (const core of cores) {
    let idx = s.indexOf(core);
    while (idx >= 0) {
      const pre = s.slice(0, idx);
      const post = s.slice(idx + core.length);
      if (/\d/.test(pre)) out.add(pre);
      if (/\d/.test(post)) out.add(post);
      idx = s.indexOf(core, idx + 1);
    }
  }
  return [...out];
}

function splitSegments(token) {
  const parts = [];
  for (const chunk of token.split(/[^A-Za-z0-9]+/).filter(Boolean)) {
    parts.push(...chunk.replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2").replace(/([a-z0-9])([A-Z])/g, "$1 $2").split(" "));
  }
  return parts.filter(Boolean);
}

function valueLooksSecret(raw, skipDescriptive = false) {
  const v = (raw || "").replace(/^["'`>]+|["'`.,;]+$/g, "");
  if (!v) return false;
  if (/^\/[A-Za-z0-9_-]+(?:\/[A-Za-z0-9_-]+)+\/?$/.test(v) && !v.split("/").some((p) => p.length > 16)) return false;
  if (UNIT_RE.test(v)) return false;
  if (/^v\d+(?:\.\d+)*$/i.test(v)) return false;
  if (/^(?:oauth[12]|http[23]|ipv[46])$/i.test(v)) return false;
  if (/^(?:sha(?:224|256|384|512|3(?:256|512|384)?)|md5|argon2(?:id|i)|bcrypt|scrypt|pbkdf2|blake2?[bds]?\d{0,3})$/i.test(v.replace(/[-_]/g, ""))) return false;
  if (/^[0-9a-f]{10,}$/i.test(v) && /[a-f]/i.test(v) && (skipDescriptive || v.length > 16)) return true;
  if (!skipDescriptive && /^[0-9a-f]{7,16}$/i.test(v) && /[a-f]/i.test(v)) return false;
  if (/^[A-Za-z]{1,3}\d+-\d{4}$/.test(v)) return false;
  if (!skipDescriptive && /^[A-Za-z]{3,}(?:-[A-Za-z]{3,})*-\d+$/i.test(v)) return false;
  if (!skipDescriptive && /^[A-Za-z]{2,}(?:-[A-Za-z0-9]{2,})+-\d+$/i.test(v)) return false;
  if (/^\d+-(?:day|days|minute|minutes|hour|hours|second|seconds|week|weeks|month|months|year|years|ms|sec|min|hr|bit|bits|byte|bytes)$/i.test(v)) return false;
  const camel = v.match(/^([A-Za-z]+)(\d+)$/);
  if (!skipDescriptive && camel && splitSegments(camel[1]).every((p) => p.length >= 3) && splitSegments(camel[1]).length >= 2) return false;
  if (/[A-Za-z]/.test(v) && /\d/.test(v)) {
    if (v.length < 6) return false;
    return true;
  }
  if (/^([A-Za-z]+-){2,}[A-Za-z]+$/.test(v)) return false;
  if (v.length >= 24) return true;
  if (v.length >= 16) {
    const classes = [/[a-z]/.test(v), /[A-Z]/.test(v), /\d/.test(v), /[^A-Za-z0-9]/.test(v)].filter(Boolean).length;
    if (classes >= 3) return true;
  }
  return false;
}

function isMeasureToken(t) {
  const lower = (t || "").toLowerCase();
  if (MEASURE_WORDS.has(lower)) return true;
  return splitSegments(t).some((seg) => {
    const s = seg.toLowerCase();
    return (
      MEASURE_WORDS.has(s) ||
      [...MEASURE_WORDS].some(
        (w) => w.length >= 5 && s.startsWith(w) && ["", "of", "is", "the", "a", "an", "s", "ing", "ed"].includes(s.slice(w.length))
      )
    );
  });
}

const UNIT_WORDS = new Set([
  "ms", "s", "sec", "secs", "second", "seconds", "m", "min", "mins", "minute", "minutes",
  "h", "hr", "hrs", "hour", "hours", "d", "day", "days", "w", "week", "weeks",
  "px", "em", "rem", "ch", "vw", "vh", "kb", "mb", "gb", "tb", "rps", "bps",
  "byte", "bytes", "request", "requests", "req",
]);

function candidateSecret(raw, between, bearer, prev, strong, after) {
  const v = (raw || "").replace(/^["'`>]+|["'`.,;]+$/g, "");
  if (!v) return false;
  if (/^\d{4}-\d{2}-\d{2}$/.test(v)) return false;
  const digitValue = /^[\d._-]+$/.test(v) ? v.replace(/\D/g, "") : null;
  const fusedFunc = /^(?:is|are|was|were|be|been|being|has|have|had|to|of|the|a|an|per|from|by)(\d{5,})$/i.exec(v);
  if ((digitValue && digitValue.length >= 5) || fusedFunc) {
    const shielded =
      between.some((t) => isMeasureToken(t) || UNIT_WORDS.has(t.toLowerCase())) ||
      (prev || []).some((t) => isMeasureToken(t)) ||
      (after || []).some((t) => UNIT_WORDS.has(t.toLowerCase()));
    return !shielded;
  }
  const shieldedCtx =
    between.some((t) => isMeasureToken(t)) || (prev || []).some((t) => isMeasureToken(t));
  if (shieldedCtx) {
    const glueTails = ["global", "items", "users", "user", "workflow", "support", "confirmed", "outages", "alpha", "beta", "app", "web"];
    const glued = /^([A-Za-z]*)(\d+)(.*)$/.exec(v);
    if (glued) {
      const pre = glued[1].toLowerCase();
      const rest = glued[3];
      const unitM = /^(?:ms|seconds?|minutes?|hours?|days?|weeks?|secs?|mins?|hrs?|s|m|h|d|w|px|em|rem|ch|vw|vh|kb|mb|gb|tb|rps|bps)?([\s\S]*)$/.exec(rest);
      const tail = unitM ? unitM[1] : rest;
      const tailOk =
        /^\d+$/.test(tail) ||
        (!/\d/.test(tail) && (tail === "" || tail === "global" || glueTails.includes(tail)));
      const funcs = ["is", "are", "was", "were", "be", "been", "being", "has", "have", "had", "to", "of", "the", "a", "an", "per", "from", "by"];
      if (tailOk && (!pre || pre === "v" || funcs.includes(pre) || MEASURE_WORDS.has(pre))) return false;
    }
  }
  const substantiveBetween = between.some(
    (t) => !/^(is|are|was|were|be|been|being|has|have|had|to|of|the|a|an|per|from|by|in|on|for|set|equals?)$/i.test(t)
  );
  const identifierLike = /^\d[A-Za-z]+$/.test(v) || /^[A-Za-z]{2,}\d{1,2}$/.test(v);
  if (!strong && substantiveBetween && identifierLike && !bearer) return false;
  if (valueLooksSecret(v, strong)) return true;
  if (bearer && v.includes(".") && v.length >= 8 && (/\d/.test(v) || v.split(".").length >= 3 || v.length >= 20)) {
    return true;
  }
  return false;
}

export function looksLikeSecretValue(text) {
  const s = text || "";
  if (SECRET_VALUE_RES.some((re) => re.test(s))) return true;
  for (const m of s.matchAll(AUTHORITY_RE)) {
    const user = m[0].slice(0, m[0].indexOf(":")).toLowerCase();
    const colons = m[0].slice(0, m[0].indexOf("@")).split(":").length - 1;
    const labelSegs = user.split(/[-._+]+/).filter(Boolean);
    const lastSeg = (labelSegs[labelSegs.length - 1] || "").replace(/\d+$/, "");
    const labelish =
      EMAIL_LABEL_SEGMENTS.has(lastSeg) ||
      [...EMAIL_LABEL_SEGMENTS].some(
        (w) => lastSeg.endsWith(w) && lastSeg.length > w.length && (w !== "to" || EMAIL_LABEL_SEGMENTS.has(lastSeg.slice(0, -2)))
      );
    if (labelish && colons === 1) continue;
    return true;
  }
  const rawTokens = s.split(/[\s:=;,\/|\\]+/).filter(Boolean);
  const entries = [];
  for (const raw of rawTokens) {
    let pieces = raw.split(/(?<=[.!?])(?=["'([{<*~`_]*[A-Z])/);
    if (pieces.length === 1) {
      const lowPieces = raw.split(/(?<=[.!?])(?=["'([{<*~`_]*[a-z])/);
      if (lowPieces.length === 2) pieces = lowPieces;
    }
    pieces.forEach((piece, pieceIdx) => {
      const t = piece.replace(/^["'`([{<*_~]+|["'`)\]}>.,;!?*_~]+$/g, "");
      if (!t) {
        if (piece === "." && entries.length) entries[entries.length - 1].dot = true;
        return;
      }
      const stripped = piece.replace(/["'`)\]}>”’*_~]+$/, "");
      const dot =
        pieceIdx < pieces.length - 1 ||
        (/[.!?]$/.test(stripped) && !/\.\.+$/.test(stripped) && !/^(?:[A-Za-z]\.)+$/.test(stripped));
      entries.push({ t, dot });
    });
  }
  const tokens = entries.map((e) => e.t);
  const dotFlags = entries.map((e) => e.dot);
  const segLists = tokens.map(splitSegments);
  for (let i = 0; i < tokens.length; i++) {
    const segs = segLists[i];
    const prev = [];
    for (let k = i - 1; k >= 0 && prev.length < 10; k--) {
      if (dotFlags[k]) break;
      prev.unshift(tokens[k]);
    }
    const afterCoreAll = [];
    if (!dotFlags[i]) {
      for (let k = i + 1; k < tokens.length && afterCoreAll.length < 10; k++) {
        afterCoreAll.push(tokens[k]);
        if (dotFlags[k]) break;
      }
    }
    for (let j = 0; j < segs.length; j++) {
      if (segs[j].toLowerCase() === "pin") {
        const nextTok = (segs[j + 1] || tokens[i + 1] || "").toLowerCase();
        const verbNext = ["the", "a", "an", "this", "that", "it", "items", "item", "all"].includes(nextTok);
        const copulaNext = ["is", "are", "was", "were"].includes(nextTok);
        const sentenceInitial = i === 0 || dotFlags[i - 1];
        if (nextTok && !copulaNext && !/^\d/.test(nextTok) && (verbNext || sentenceInitial)) continue;
      }
      const segLower0 = segs[j].toLowerCase();
      const strippedSeg = segLower0.replace(/\d+/g, "");
      const innocentSeg = NON_SECRET_SEGMENTS.has(strippedSeg) || NON_SECRET_SEGMENTS.has(strippedSeg.replace(/s$/, ""));
      const fusedList = innocentSeg ? [] : fusedRemainders(segs[j]);
      for (const fused of fusedList) {
        if (candidateSecret(fused, [], segLower0.includes("bearer"), prev, segLower0.includes("pass") || segLower0.endsWith("pwd"))) return true;
      }
      const segDigitGroups = segs[j].match(/\d+/g) || [];
      const segGroups = segDigitGroups.join("");
      const fusedDigits = segGroups;
      if (!isSecretSegment(segs[j]) && fusedList.length === 0) continue;
      const segLower = segs[j].toLowerCase();
      const bearer = segLower.includes("bearer");
      const strong = segLower.includes("pass") || segLower.endsWith("pwd");
      const prevAll = [...segs.slice(0, j), ...prev];
      const afterAll = [...segs.slice(j + 1), ...afterCoreAll];
      let leftRun = "";
      let leftGroups = 0;
      for (let k = j - 1; k >= 0; k--) {
        const gs = segs[k].match(/\d+/g) || [];
        if (!gs.length) break;
        leftRun = gs.join("") + leftRun;
        leftGroups += gs.length;
      }
      let rightRun = "";
      let rightGroups = 0;
      for (let k = j + 1; k < segs.length; k++) {
        const gs = segs[k].match(/\d+/g) || [];
        if (!gs.length) break;
        rightRun += gs.join("");
        rightGroups += gs.length;
      }
      const combinedRun = leftRun + segGroups + rightRun;
      const combinedGroups = leftGroups + rightGroups + (segGroups ? 1 : 0);
      if (combinedGroups >= 2 && combinedRun.length >= 5 && candidateSecret(combinedRun, [], bearer, prevAll, strong)) return true;
      const dateLike = (t) => /^\d{4}-\d{2}-\d{2}$/.test(t) || /^[A-Za-z]{1,3}\d+-\d{4}$/.test(t);
      let leftTokRun = "";
      let leftTokGroups = 0;
      const leftTokList = [];
      for (let k = i - 1; k >= 0; k--) {
        if (dotFlags[k]) break;
        const gs = tokens[k].match(/\d+/g) || [];
        if (!gs.length || tokens[k].replace(/\d/g, "").length > 4 || /^[Qq][1-4]$/.test(tokens[k])) break;
        leftTokRun = gs.join("") + leftTokRun;
        leftTokGroups += gs.length;
        leftTokList.unshift(tokens[k]);
      }
      if (leftTokList.length === 1 && dateLike(leftTokList[0])) {
        leftTokRun = "";
        leftTokGroups = 0;
      }
      let rightTokRun = "";
      let rightTokGroups = 0;
      const rightTokList = [];
      if (!dotFlags[i]) {
        for (let k = i + 1; k < tokens.length; k++) {
          const gs = tokens[k].match(/\d+/g) || [];
          if (!gs.length || tokens[k].replace(/\d/g, "").length > 4 || /^[Qq][1-4]$/.test(tokens[k])) break;
          rightTokRun += gs.join("");
          rightTokGroups += gs.length;
          rightTokList.push(tokens[k]);
          if (dotFlags[k]) break;
        }
      }
      if (rightTokList.length === 1 && dateLike(rightTokList[0])) {
        rightTokRun = "";
        rightTokGroups = 0;
      }
      const combinedTokRun = leftTokRun + segGroups + rightTokRun;
      if (leftTokGroups + rightTokGroups + segDigitGroups.length >= 2 && combinedTokRun.length >= 5 && candidateSecret(combinedTokRun, [], bearer, prevAll, strong)) return true;
      let segRunB = fusedDigits;
      let segRunBParts = fusedDigits ? 1 : 0;
      for (let k = j - 1; k >= 0; k--) {
        const skipPureSegB = k < j - 1 && segRunBParts === 0 && /^\d+$/.test(segs[k]);
        const trailDigits = (segs[k].match(/\d+/g) || []).join("");
        if (trailDigits) {
          segRunB = trailDigits + segRunB;
          segRunBParts++;
          if (segRunBParts >= 2 && candidateSecret(segRunB, segs.slice(k + 1, j), bearer, afterAll, strong)) return true;
        } else {
          segRunB = "";
          segRunBParts = 0;
        }
        if (!skipPureSegB && !/^[A-Za-z]{3,}(?:-[A-Za-z]{3,})*-\d+$/.test(segs.slice(0, k + 1).join("-")) && candidateSecret(segs[k], segs.slice(k + 1, j), bearer, afterAll, strong)) return true;
        const joined = segs.slice(0, k + 1).join("");
        const joinedRawB = segs.slice(0, k + 1).join("-");
        if (!skipPureSegB && joined !== segs[k] && !/^\d+-[A-Za-z]{3,}(?:-[A-Za-z]{3,})*$/.test(joinedRawB) && !/^[A-Za-z]{3,}(?:-[A-Za-z]{3,})*-\d+$/.test(joinedRawB) && !/^[A-Za-z]{2,}(?:-[A-Za-z0-9]{2,})+-\d+$/.test(joinedRawB) && !/^\d+-(?:day|days|minute|minutes|hour|hours|second|seconds|week|weeks|month|months|year|years|ms|sec|min|hr|bit|bits|byte|bytes)$/i.test(joinedRawB) && candidateSecret(joined, segs.slice(k + 1, j), bearer, afterAll, strong)) return true;
      }
      const betweenSegs = [];
      let segRun = fusedDigits;
      let segRunParts = fusedDigits ? 1 : 0;
      let segRunBetween = [];
      for (let k = j + 1; k < segs.length; k++) {
        const skipPureSeg = k > j + 1 && segRunParts === 0 && /^\d+$/.test(segs[k]);
        const leadDigits = (segs[k].match(/\d+/g) || []).join("");
        if (leadDigits) {
          if (!segRun) segRunBetween = [...betweenSegs];
          segRun += leadDigits;
          segRunParts++;
          if (segRunParts >= 2 && candidateSecret(segRun, segRunBetween, bearer, prevAll, strong)) return true;
        } else {
          segRun = "";
          segRunParts = 0;
        }
        if (!skipPureSeg && candidateSecret(segs[k], betweenSegs, bearer, prevAll, strong)) return true;
        const joined = segs.slice(k).join("");
        const joinedRaw = segs.slice(k).join("-");
        if (!skipPureSeg && joined !== segs[k] && !/^[A-Za-z]{3,}(?:-[A-Za-z]{3,})*-\d+$/.test(joinedRaw) && !/^[A-Za-z]{2,}(?:-[A-Za-z0-9]{2,})+-\d+$/.test(joinedRaw) && !/^\d+-(?:day|days|minute|minutes|hour|hours|second|seconds|week|weeks|month|months|year|years|ms|sec|min|hr|bit|bits|byte|bytes)$/i.test(joinedRaw) && candidateSecret(joined, betweenSegs, bearer, prevAll, strong)) return true;
        betweenSegs.push(segs[k]);
      }
      if (!dotFlags[i]) {
        const between = [...segs.slice(j + 1)];
        let digitRun = fusedDigits;
        let digitRunParts = fusedDigits ? 1 : 0;
        let runBetween = [];
        for (let k = i + 1; k <= Math.min(i + 10, tokens.length - 1); k++) {
          const tokGroup = tokens[k].replace(/\d/g, "").length <= 4 && !/^[Qq][1-4]$/.test(tokens[k]) ? (tokens[k].match(/\d+/g) || []).join("") : "";
          if (tokGroup) {
            if (!digitRun) runBetween = [...between];
            digitRun += tokGroup;
            digitRunParts++;
            if (digitRunParts >= 2 && digitRun.length >= 5 && candidateSecret(digitRun, runBetween, bearer, prevAll, strong, [tokens[k + 1] || ""])) return true;
          } else {
            digitRun = "";
            digitRunParts = 0;
            runBetween = null;
          }
          if (candidateSecret(tokens[k], between, bearer, prevAll, strong, [tokens[k + 1] || ""])) return true;
          if (k + 1 <= Math.min(i + 10, tokens.length - 1) && /\d/.test(tokens[k]) && /\d/.test(tokens[k + 1]) && !(/^[Qq][1-4]$/.test(tokens[k]) && /^\d{4}$/.test(tokens[k + 1])) && candidateSecret(tokens[k] + tokens[k + 1], between, bearer, prevAll, strong)) return true;
          between.push(tokens[k]);
          if (dotFlags[k]) break;
        }
      }
      const afterCore = [...segs.slice(0, j), ...afterAll];
      let digitRunB = fusedDigits;
      let digitRunBParts = fusedDigits ? 1 : 0;
      for (let k = i - 1; k >= Math.max(0, i - 10); k--) {
        if (dotFlags[k]) break;
        const betweenRev = tokens.slice(k + 1, i);
        const tokGroupB = tokens[k].replace(/\d/g, "").length <= 4 && !/^[Qq][1-4]$/.test(tokens[k]) ? (tokens[k].match(/\d+/g) || []).join("") : "";
        if (tokGroupB) {
          digitRunB = tokGroupB + digitRunB;
          digitRunBParts++;
          if (digitRunBParts >= 2 && candidateSecret(digitRunB, betweenRev, bearer, afterCore, strong)) return true;
        } else {
          digitRunB = "";
          digitRunBParts = 0;
        }
        if (candidateSecret(tokens[k], betweenRev, bearer, afterCore, strong)) return true;
        if (k + 1 < i && /\d/.test(tokens[k]) && /\d/.test(tokens[k + 1]) && !(/^[Qq][1-4]$/.test(tokens[k]) && /^\d{4}$/.test(tokens[k + 1])) && candidateSecret(tokens[k] + tokens[k + 1], betweenRev, bearer, afterCore, strong)) return true;
      }
    }
  }
  return false;
}

export function headlineTooLong(text) {
  return (text || "").trim().length > HEADLINE_CAP;
}
