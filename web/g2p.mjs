// Indonesian text -> Piper phonemes, like piper.phonemize_espeak in Python (espeak-ng, voice "id").
// The espeak-ng npm build only has the CLI, which drops punctuation. Piper keeps each clause's terminator
// (plus a space after , : ;), so split clauses here and phonemize each one alone.
const TERM = /([.,!?;:]+)(?=\s|$)/;

export function makeG2P(ESpeakNg, moduleOpts = {}) {
  async function espeak(text) {
    const e = await ESpeakNg({ ...moduleOpts, arguments: ["--phonout", "out", "-q", "-b=1", "--ipa=3", "-v", "id", text] });
    return e.FS.readFile("out", { encoding: "utf8" });
  }
  // Returns one phoneme list per sentence; each phoneme is one Unicode code point (NFD), as in Piper.
  return async function phonemize(text) {
    const parts = text.replace(/\s+/g, " ").trim().split(TERM);
    const sentences = [];
    let cur = [];
    for (let i = 0; i < parts.length; i += 2) {
      const clause = parts[i].trim();
      const term = parts[i + 1] ? parts[i + 1][0] : "";
      let ph = clause ? (await espeak(clause)).replace(/‍/g, "").trim().split(/\n+/).join(" ") : "";
      ph += term;
      if (",:;".includes(term) && term) ph += " ";
      cur.push(...Array.from(ph.normalize("NFD")));
      if (".!?".includes(term) && term) {
        sentences.push(cur);
        cur = [];
      }
    }
    if (cur.length) sentences.push(cur);
    return sentences;
  };
}

export function phonemeIds(sentences, idMap) {
  const ids = [];
  for (const s of sentences) {
    ids.push(...idMap["^"], ...idMap["_"]);
    for (const p of s) if (idMap[p]) ids.push(...idMap[p], ...idMap["_"]);
    ids.push(...idMap["$"]);
  }
  return ids;
}
