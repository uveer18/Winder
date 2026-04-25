import { execFile, spawn } from "child_process";
import { promisify } from "util";
import * as path from "path";
import * as fs from "fs";
import * as os from "os";
import { getPreferenceValues, environment, Icon } from "@raycast/api";

// Re-export for convenience
export type ViewMode = "list" | "grid";

const execFileAsync = promisify(execFile);

// ── Types ──────────────────────────────────────────────────────────────────────

export interface Preferences {
  geminiApiKey: string;
  Path: string;
}

export interface SearchResult {
  fileName: string;
  filePath: string;
  fileType: FileType;
  extension: string;
  score: number;
  sizeBytes: number;
  modified: string;
}

export type FileType = "image" | "audio" | "pdf" | "text" | "video" | "code";

export const TYPE_ICONS: Record<FileType, Icon> = {
  image: Icon.Image,
  audio: Icon.Music,
  pdf: Icon.Document,
  text: Icon.Text,
  video: Icon.Video,
  code: Icon.Code,
};

// ── Constants ─────────────────────────────────────────────────────────────────

const INDEXER_SCRIPT = path.join(environment.assetsPath, "indexer.py");
const DB_DIR = path.join(os.homedir(), ".desktop_search_db");
const INDEX_STATE_FILE = path.join(DB_DIR, "index_state.json");

// ── Helpers ───────────────────────────────────────────────────────────────────

function getPythonCmd(): string {
  return process.platform === "win32" ? "python" : "python3";
}

export function getDesktopPath(): string {
  const prefs = getPreferenceValues<Preferences>();
  if (prefs.Path?.trim()) return prefs.Path.trim();

  // Check standard Desktop path first, then OneDrive-synced Desktop
  const standard = path.join(os.homedir(), "Desktop");
  if (fs.existsSync(standard)) return standard;

  const oneDrive = path.join(os.homedir(), "OneDrive", "Desktop");
  if (fs.existsSync(oneDrive)) return oneDrive;

  return standard; // fallback
}

export function getFileMeta(filePath: string): IndexFileMeta {
  try {
    const stats = fs.statSync(filePath);
    return {
      path: filePath,
      name: path.basename(filePath),
      size: stats.size,
      date: stats.mtime.toISOString(),
    };
  } catch {
    return {
      path: filePath,
      name: path.basename(filePath),
      size: 0,
      date: new Date().toISOString(),
    };
  }
}

// ── Index Progress ────────────────────────────────────────────────────────────

export interface IndexProgress {
  current: number;
  total: number;
  currentFile: string;
  indexed: number;
  skipped: number;
  failed: number;
}

export interface IndexFileMeta {
  path: string;
  name: string;
  size: number;
  date: string;
}

export interface IndexSummary {
  indexed: number;
  skipped: number;
  failed: number;
  total: number;
  indexedFiles: string[];
  skippedFiles: string[];
  failedFiles: string[];
}

export async function indexDesktop(
  onProgress: (p: IndexProgress) => void,
  forceReindex = false,
): Promise<IndexSummary> {
  const prefs = getPreferenceValues<Preferences>();
  const pythonCmd = getPythonCmd();

  const args = [INDEXER_SCRIPT, "index", "--path", getDesktopPath()];
  if (forceReindex) args.push("--force");

  const env = {
    ...process.env,
    GEMINI_API_KEY: prefs.geminiApiKey,
    PYTHONIOENCODING: "utf-8",
  };

  return new Promise((resolve, reject) => {
    console.log(`[Winder] Running: ${pythonCmd} ${args.join(" ")}`);

    const child = spawn(pythonCmd, args, {
      env,
      cwd: path.dirname(INDEXER_SCRIPT),
    });

    let stdout = "";
    let stderr = "";
    let indexed = 0;
    let skipped = 0;
    let failed = 0;
    let total = 0;

    child.stdout.on("data", (data: Buffer) => {
      const text = data.toString();
      stdout += text;

      const lines = text.split("\n");
      for (const line of lines) {
        const foundMatch = line.match(/Found (\d+) supported files/);
        if (foundMatch) {
          total = parseInt(foundMatch[1], 10);
        }

        const earlySkip = line.match(/^Skipped:\s*(\d+)/);
        if (earlySkip) skipped = parseInt(earlySkip[1], 10);

        const indexingMatch = line.match(/Indexing \[(\w+)\] (.+)/);
        if (indexingMatch) {
          indexed++;
          onProgress({
            current: indexed + skipped + failed,
            total,
            currentFile: indexingMatch[2].trim(),
            indexed,
            skipped,
            failed,
          });
        }

        // Final summary counts (override running counts)
        const skipMatch = line.match(/Skipped\s*:\s*(\d+)/);
        if (skipMatch) skipped = parseInt(skipMatch[1], 10);

        const failMatch = line.match(/Failed\s*:\s*(\d+)/);
        if (failMatch) failed = parseInt(failMatch[1], 10);

        const indexedMatch = line.match(/Indexed\s*:\s*(\d+)/);
        if (indexedMatch) indexed = parseInt(indexedMatch[1], 10);
      }
    });

    child.stderr.on("data", (data: Buffer) => {
      stderr += data.toString();
    });

    child.on("close", (code: number) => {
      if (code !== 0) {
        const errorDetail = (stderr || stdout).slice(-500);
        console.error(`[Winder] Indexer stderr: ${stderr}`);
        console.error(`[Winder] Indexer stdout: ${stdout}`);
        reject(new Error(`Indexer failed (exit ${code}): ${errorDetail}`));
      } else {
        const indexedFiles: string[] = [];
        const skippedFiles: string[] = [];
        const failedFiles: string[] = [];

        for (const match of stdout.matchAll(/^\s*\+\s+(.+)$/gm))
          indexedFiles.push(match[1].trim());
        for (const match of stdout.matchAll(/^\s*=\s+(.+)$/gm))
          skippedFiles.push(match[1].trim());
        for (const match of stdout.matchAll(/^\s*x\s+(.+)$/gm))
          failedFiles.push(match[1].trim());

        resolve({
          indexed,
          skipped,
          failed,
          total,
          indexedFiles,
          skippedFiles,
          failedFiles,
        });
      }
    });

    child.on("error", (err: Error) => {
      reject(
        new Error(
          `Failed to start Python: ${err.message}. Make sure Python is installed and on PATH.`,
        ),
      );
    });
  });
}

// ── Search Cache ──────────────────────────────────────────────────────────────

interface CacheEntry {
  results: SearchResult[];
  timestamp: number;
}

const searchCache = new Map<string, CacheEntry>();
const CACHE_TTL_MS = 5 * 60 * 1000; // 5 minutes
const CACHE_MAX_SIZE = 20;

function getCacheKey(
  queryText?: string,
  queryImagePath?: string,
  topK?: number,
): string {
  const normalizedQuery = queryText?.trim().toLowerCase() ?? "";
  const normalizedImagePath = queryImagePath?.trim() ?? "";
  return `${normalizedQuery}|${normalizedImagePath}|${topK || 15}`;
}

function parseJsonArrayFromStdout(stdout: string): Array<{
  file_name: string;
  file_path: string;
  file_type: string;
  score: number;
  modified: string;
  size_bytes: number;
}> {
  const trimmed = stdout.trim();
  if (!trimmed) return [];

  try {
    return JSON.parse(trimmed);
  } catch {
    const start = trimmed.indexOf("[");
    const end = trimmed.lastIndexOf("]");
    if (start === -1 || end === -1 || end <= start) {
      throw new Error("Indexer returned non-JSON output");
    }
    return JSON.parse(trimmed.slice(start, end + 1));
  }
}

function pruneCache() {
  const now = Date.now();
  for (const [key, entry] of searchCache) {
    if (now - entry.timestamp > CACHE_TTL_MS) {
      searchCache.delete(key);
    }
  }
  // Evict oldest if over max size
  while (searchCache.size > CACHE_MAX_SIZE) {
    const oldestKey = searchCache.keys().next().value;
    if (oldestKey) searchCache.delete(oldestKey);
  }
}

export async function searchDesktop(
  queryText?: string,
  queryImagePath?: string,
  topK = 15,
  fileType = "all",
): Promise<SearchResult[]> {
  const normalizedQueryText = queryText?.trim();
  const normalizedQueryImagePath = queryImagePath?.trim();

  // Check cache first
  const cacheKey =
    getCacheKey(normalizedQueryText, normalizedQueryImagePath, topK) +
    `|${fileType}`;
  pruneCache();
  const cached = searchCache.get(cacheKey);
  if (cached && Date.now() - cached.timestamp < CACHE_TTL_MS) {
    return cached.results;
  }

  const prefs = getPreferenceValues<Preferences>();
  const pythonCmd = getPythonCmd();

  const args = [INDEXER_SCRIPT, "search"];
  if (normalizedQueryText) {
    args.push("--text", normalizedQueryText);
  } else if (normalizedQueryImagePath) {
    args.push("--image", normalizedQueryImagePath);
  } else {
    return [];
  }

  if (fileType && fileType !== "all") {
    args.push("--type", fileType);
  }

  args.push("--top", String(topK));
  args.push("--json");

  const env = {
    ...process.env,
    GEMINI_API_KEY: prefs.geminiApiKey,
    PYTHONIOENCODING: "utf-8",
  };

  try {
    const { stdout } = await execFileAsync(pythonCmd, args, {
      env,
      cwd: path.dirname(INDEXER_SCRIPT),
      maxBuffer: 10 * 1024 * 1024,
    });

    const results = parseJsonArrayFromStdout(stdout);

    const mapped = results.map((r) => ({
      fileName: r.file_name,
      filePath: r.file_path,
      fileType: r.file_type as FileType,
      extension: path.extname(r.file_name).toLowerCase(),
      score: Math.round(r.score * 100),
      sizeBytes: r.size_bytes,
      modified: r.modified,
    }));

    searchCache.set(cacheKey, { results: mapped, timestamp: Date.now() });

    return mapped;
  } catch (err: unknown) {
    const stderrDetail =
      typeof err === "object" &&
      err !== null &&
      "stderr" in err &&
      typeof (err as { stderr?: unknown }).stderr === "string"
        ? ((err as { stderr: string }).stderr || "").trim()
        : "";
    const stdoutDetail =
      typeof err === "object" &&
      err !== null &&
      "stdout" in err &&
      typeof (err as { stdout?: unknown }).stdout === "string"
        ? ((err as { stdout: string }).stdout || "").trim()
        : "";
    const message =
      err instanceof Error
        ? err.message
        : typeof err === "string"
          ? err
          : "Unknown error";
    const detail = stderrDetail || stdoutDetail;
    const extra = detail ? ` (${detail.slice(0, 240)})` : "";
    throw new Error(`Search failed: ${message}${extra}`);
  }
}

export async function getIndexedCount(): Promise<number> {
  try {
    if (fs.existsSync(INDEX_STATE_FILE)) {
      const state = JSON.parse(fs.readFileSync(INDEX_STATE_FILE, "utf-8"));
      return Object.keys(state).length;
    }
  } catch {
    // fall through
  }
  return 0;
}

// ── Fast Local Keyword Search ────────────────────────────────────────────────
// Reads index_state.json directly and performs token-based matching in Node.js.
// This provides instant results while the slower semantic search loads.
//
// Optimizations:
//   - In-memory cache of parsed index state (invalidated by mtime check)
//   - Prefix + substring token matching with diminishing weights
//   - Bigram overlap for partial/fuzzy word matching
//   - Path-segment scoring (parent folder matches)
//   - Reciprocal Rank Fusion for merging keyword + semantic results

interface IndexStateEntry {
  id?: string;
  hash?: string;
  size?: number;
  mtime_ns?: number;
  metadata?: {
    file_path?: string;
    file_name?: string;
    file_type?: string;
    extension?: string;
    size_bytes?: number;
    modified?: string;
  };
  search_document?: string;
}

// ── Index cache ──────────────────────────────────────────────────────────────
// Avoid re-reading + re-parsing the JSON on every keystroke. We cache in
// memory and only re-read when the file's mtime changes.

interface IndexCache {
  mtimeMs: number;
  state: Record<string, IndexStateEntry>;
}

let _indexCache: IndexCache | null = null;

function loadIndexStateCached(): Record<string, IndexStateEntry> {
  try {
    if (!fs.existsSync(INDEX_STATE_FILE)) return {};
    const stat = fs.statSync(INDEX_STATE_FILE);
    if (_indexCache && _indexCache.mtimeMs === stat.mtimeMs) {
      return _indexCache.state;
    }
    const raw = fs.readFileSync(INDEX_STATE_FILE, "utf-8");
    const state = JSON.parse(raw);
    if (!state || typeof state !== "object") return {};
    _indexCache = { mtimeMs: stat.mtimeMs, state };
    return state;
  } catch {
    return {};
  }
}

// ── Tokenization ─────────────────────────────────────────────────────────────

function tokenize(text: string): string[] {
  return text.toLowerCase().match(/[a-z0-9]+/g) || [];
}

/** Character bigrams for fuzzy/partial matching. */
function bigrams(text: string): Set<string> {
  const s = new Set<string>();
  const lower = text.toLowerCase();
  for (let i = 0; i < lower.length - 1; i++) {
    s.add(lower.slice(i, i + 2));
  }
  return s;
}

/** Sørensen–Dice coefficient between two bigram sets (0..1). */
function bigramSimilarity(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let intersection = 0;
  for (const bg of a) {
    if (b.has(bg)) intersection++;
  }
  return (2 * intersection) / (a.size + b.size);
}

// ── BM25 with prefix/substring awareness ─────────────────────────────────────
// Unlike standard BM25, this awards partial credit when a query token is a
// prefix of a doc token (weight 0.6) or a substring (weight 0.3).

function bm25ScoreDoc(
  queryTokens: string[],
  docTokens: string[],
  avgDocLen: number,
  totalDocs: number,
  docFreqs: Map<string, number>,
): number {
  if (docTokens.length === 0 || queryTokens.length === 0) return 0;

  const k1 = 1.2;
  const b = 0.75;

  // Pre-compute token counts
  const tokenCounts = new Map<string, number>();
  for (const t of docTokens) {
    tokenCounts.set(t, (tokenCounts.get(t) || 0) + 1);
  }

  let score = 0;
  for (const qt of queryTokens) {
    // Exact match
    let freq = tokenCounts.get(qt) || 0;
    let matchWeight = 1.0;

    // If no exact match, try prefix then substring
    if (freq === 0) {
      for (const dt of docTokens) {
        if (dt.startsWith(qt)) {
          freq++;
          matchWeight = 0.6;
        } else if (dt.includes(qt) && qt.length >= 2) {
          freq++;
          matchWeight = 0.3;
        }
      }
    }

    if (freq === 0) continue;

    const df = docFreqs.get(qt) || 1;
    const idf = Math.log(1 + (totalDocs - df + 0.5) / (df + 0.5));
    const denom = freq + k1 * (1 - b + (b * docTokens.length) / avgDocLen);
    score += matchWeight * idf * ((freq * (k1 + 1)) / denom);
  }
  return score;
}

// ── Filename priority ────────────────────────────────────────────────────────

function filenamePriority(queryTokens: string[], fileName: string): number {
  if (queryTokens.length === 0) return 0;

  const nameLower = fileName.toLowerCase();
  const stemLower = path.parse(fileName).name.toLowerCase();
  const normalizedQuery = queryTokens.join(" ");
  const nameTokens = new Set(tokenize(stemLower));

  // Exact match
  if (stemLower === normalizedQuery || nameLower === normalizedQuery) return 1.0;
  // Prefix match
  if (stemLower.startsWith(normalizedQuery) || nameLower.startsWith(normalizedQuery)) return 0.88;
  // All query tokens present in filename
  if (queryTokens.every((t) => nameTokens.has(t) || stemLower.includes(t))) return 0.76;
  // Contiguous substring
  if (stemLower.includes(normalizedQuery) || nameLower.includes(normalizedQuery)) return 0.64;

  // Partial token overlap
  const overlap = queryTokens.filter((t) => nameTokens.has(t) || stemLower.includes(t)).length;
  return (overlap / queryTokens.length) * 0.50;
}

// ── Path-segment scoring ─────────────────────────────────────────────────────
// Awards extra credit when query tokens appear in parent folder names.

function pathSegmentScore(queryTokens: string[], filePath: string): number {
  if (queryTokens.length === 0) return 0;
  const segments = filePath
    .replace(/\\/g, "/")
    .split("/")
    .slice(0, -1)            // exclude the filename itself
    .map((s) => s.toLowerCase());
  if (segments.length === 0) return 0;

  const segmentText = segments.join(" ");
  const matched = queryTokens.filter(
    (t) => segmentText.includes(t),
  ).length;
  return (matched / queryTokens.length) * 0.35;
}

// ── Main keyword search ──────────────────────────────────────────────────────

interface CandidateDoc {
  filePath: string;
  fileName: string;
  fileType: string;
  extension: string;
  sizeBytes: number;
  modified: string;
  tokens: string[];
  rawText: string;
}

export function keywordSearchLocal(
  queryText: string,
  topK = 30,
  fileType = "all",
): SearchResult[] {
  const normalizedQuery = queryText.trim().toLowerCase();
  if (!normalizedQuery) return [];

  const state = loadIndexStateCached();
  if (Object.keys(state).length === 0) return [];

  const queryTokens = tokenize(normalizedQuery);
  if (queryTokens.length === 0) return [];

  const queryBigrams = bigrams(normalizedQuery);

  // ── Phase 1: fast candidate filtering ──
  // A doc is a candidate if any query token appears as a substring in its
  // text (filename + search_document). This is broader than exact-token
  // matching and catches prefix/partial hits.
  const candidates: CandidateDoc[] = [];
  const entries = Object.entries(state);

  for (const [filePath, entry] of entries) {
    if (!entry || typeof entry !== "object") continue;
    const meta = entry.metadata || {};
    const detectedType = meta.file_type || "text";
    if (fileType !== "all" && detectedType !== fileType) continue;

    const fileName = meta.file_name || path.basename(filePath);
    const searchDoc = entry.search_document || fileName;
    const text = `${fileName} ${searchDoc}`.toLowerCase();

    // Quick gate: at least one query token must appear as substring
    if (!queryTokens.some((t) => text.includes(t))) {
      // Fallback: check bigram similarity for near-misses / typos
      if (bigramSimilarity(queryBigrams, bigrams(fileName)) < 0.25) {
        continue;
      }
    }

    const tokens = tokenize(text);
    candidates.push({
      filePath,
      fileName,
      fileType: detectedType,
      extension: meta.extension || path.extname(fileName).toLowerCase(),
      sizeBytes: meta.size_bytes || entry.size || 0,
      modified: meta.modified || "",
      tokens,
      rawText: text,
    });
  }

  if (candidates.length === 0) return [];

  // ── Phase 2: document frequency computation (over candidates only) ──
  const docFreqs = new Map<string, number>();
  for (const doc of candidates) {
    const unique = new Set(doc.tokens);
    for (const t of unique) {
      docFreqs.set(t, (docFreqs.get(t) || 0) + 1);
    }
    // Also add doc-freq for tokens that query tokens are a prefix of
    for (const qt of queryTokens) {
      for (const dt of unique) {
        if (dt.startsWith(qt) && dt !== qt) {
          docFreqs.set(qt, (docFreqs.get(qt) || 0) + 1);
          break; // count at most once per doc
        }
      }
    }
  }

  const avgDocLen =
    candidates.reduce((sum, d) => sum + d.tokens.length, 0) /
    Math.max(candidates.length, 1);

  // ── Phase 3: multi-signal scoring ──
  const scored = candidates.map((doc) => {
    const bm25 = bm25ScoreDoc(
      queryTokens,
      doc.tokens,
      avgDocLen,
      candidates.length,
      docFreqs,
    );
    const fnPriority = filenamePriority(queryTokens, doc.fileName);
    const pathBoost = pathSegmentScore(queryTokens, doc.filePath);
    const fuzzy = bigramSimilarity(queryBigrams, bigrams(doc.fileName));

    // Weighted combination
    const score =
      bm25 * 0.55 +
      fnPriority * 0.25 +
      pathBoost * 0.10 +
      fuzzy * 0.10;

    return { doc, score };
  });

  scored.sort((a, b) => b.score - a.score);

  // Normalize scores to 0..100
  const maxScore = scored[0]?.score || 1;

  return scored.slice(0, topK).map(({ doc, score }) => ({
    fileName: doc.fileName,
    filePath: doc.filePath,
    fileType: doc.fileType as FileType,
    extension: doc.extension,
    score: Math.round(Math.min((score / maxScore) * 100, 100)),
    sizeBytes: doc.sizeBytes,
    modified: doc.modified,
  }));
}

// ── Reciprocal Rank Fusion merge ─────────────────────────────────────────────
// Instead of simple max-score, RRF combines rankings from keyword and semantic
// search, giving well-ranked items in *either* list a boost. This is the
// standard technique used in hybrid search systems (Elasticsearch, Vespa, etc.).

const RRF_K = 60; // smoothing constant (standard value)

export function mergeSearchResults(
  keywordResults: SearchResult[],
  semanticResults: SearchResult[],
): SearchResult[] {
  // Build rank maps (1-indexed)
  const kwRank = new Map<string, number>();
  keywordResults.forEach((r, i) => kwRank.set(r.filePath, i + 1));

  const semRank = new Map<string, number>();
  semanticResults.forEach((r, i) => semRank.set(r.filePath, i + 1));

  // Collect all unique file paths
  const allPaths = new Set([...kwRank.keys(), ...semRank.keys()]);

  // Data lookup
  const dataMap = new Map<string, SearchResult>();
  for (const r of keywordResults) dataMap.set(r.filePath, r);
  for (const r of semanticResults) dataMap.set(r.filePath, r); // semantic overwrites

  // Compute RRF score
  const fused: { filePath: string; rrfScore: number }[] = [];
  for (const fp of allPaths) {
    const kr = kwRank.get(fp);
    const sr = semRank.get(fp);
    let rrfScore = 0;
    if (kr !== undefined) rrfScore += 1 / (RRF_K + kr);
    if (sr !== undefined) rrfScore += 1 / (RRF_K + sr);
    fused.push({ filePath: fp, rrfScore });
  }

  fused.sort((a, b) => b.rrfScore - a.rrfScore);

  // Normalize RRF to 0..100 for display
  const maxRRF = fused[0]?.rrfScore || 1;

  return fused.map(({ filePath, rrfScore }) => {
    const data = dataMap.get(filePath)!;
    return {
      ...data,
      score: Math.round((rrfScore / maxRRF) * 100),
    };
  });
}

