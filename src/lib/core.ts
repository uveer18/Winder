import { execFile, spawn } from "child_process";
import { promisify } from "util";
import * as path from "path";
import * as fs from "fs";
import * as os from "os";
import { getPreferenceValues, environment, Icon } from "@raycast/api";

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
