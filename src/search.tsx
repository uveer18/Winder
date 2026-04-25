import {
  List,
  Grid,
  ActionPanel,
  Action,
  Icon,
  Color,
  showToast,
  Toast,
  openExtensionPreferences,
  useNavigation,
} from "@raycast/api";
import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { useCachedPromise } from "@raycast/utils";
import {
  searchDesktop,
  keywordSearchLocal,
  mergeSearchResults,
  getIndexedCount,
  SearchResult,
  FileType,
  TYPE_ICONS,
  ViewMode,
} from "./lib/core";
import ImageSearchCommand from "./image-search";

// ── Type styling ──────────────────────────────────────────────────────────────

const TYPE_COLORS: Record<FileType, Color> = {
  image: Color.Magenta,
  audio: Color.Yellow,
  pdf: Color.Orange,
  text: Color.Blue,
  video: Color.Purple,
  code: Color.Green,
};

// ── Fixed-width formatting helpers ────────────────────────────────────────────
// We use exactly 3 accessories per row, each with a deterministic width:
//   1. Type tag  — colored pill, all padded to same char count
//   2. Score tag — colored pill, all padded to same char count
//   3. Info text — single combined string "  8.2 KB  ·  25 Apr"
//
// Combining size + date into ONE accessor eliminates the column-drift that
// happens when Raycast independently sizes 4+ accessories of mixed types.

const FS = "\u2007"; // figure space — same width as a digit in all fonts

function fixedWidth(text: string, width: number): string {
  if (text.length > width) return text.slice(0, width - 1) + "…";
  return text.padStart(width, FS);
}

function typeTag(fileType: FileType) {
  // Pad all labels to exactly 5 chars using figure spaces (not regular spaces
  // which Raycast may trim from tags).
  const labels: Record<string, string> = {
    image: "image",
    audio: "audio",
    video: "video",
    text:  `${FS}text${FS}`,
    code:  `${FS}code${FS}`,
    pdf:   `${FS}${FS}pdf${FS}${FS}`,
  };
  return {
    tag: { value: labels[fileType] || fileType, color: TYPE_COLORS[fileType] },
    tooltip: `File type: ${fileType}`,
  };
}

function scoreTag(score: number) {
  const color =
    score >= 85
      ? Color.Green
      : score >= 60
        ? Color.Yellow
        : Color.SecondaryText;
  // Always 4 chars: "100%" or " 81%" (figure-space padded)
  const label = `${score}%`.padStart(4, FS);
  return { tag: { value: label, color }, tooltip: `${score}% relevance` };
}

function formatSizeShort(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatDateShort(dateStr: string): string {
  if (!dateStr) return "";
  try {
    const d = new Date(dateStr);
    if (isNaN(d.getTime())) return "";
    const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    const day = String(d.getDate()).padStart(2, FS);
    return `${day} ${months[d.getMonth()]}`;
  } catch {
    return "";
  }
}

/**
 * Combined size + date string with fixed-width formatting.
 * Result is always the same character width regardless of values:
 *   "  3.8 KB  ·  25 Apr"
 *   " 11.5 KB  ·   4 Jan"
 */
function infoText(bytes: number, dateStr: string): string {
  const sizeRaw = formatSizeShort(bytes);
  const dateRaw = formatDateShort(dateStr);

  const size = fixedWidth(sizeRaw, 8);
  const date = fixedWidth(dateRaw, 6);

  return `${size} · ${date}`;
}

// ── Debounce hook ─────────────────────────────────────────────────────────────

function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), delayMs);
    return () => clearTimeout(timer);
  }, [value, delayMs]);
  return debounced;
}

// ── Truncate helper ───────────────────────────────────────────────────────────

function truncateMiddle(text: string, maxLen: number): string {
  if (text.length <= maxLen) return text;
  const keep = Math.floor((maxLen - 3) / 2);
  return `${text.slice(0, keep)}…${text.slice(-keep)}`;
}

// ── Shared actions builder ────────────────────────────────────────────────────

function resultActions(
  result: SearchResult,
  viewMode: ViewMode,
  onToggleView: () => void,
) {
  return (
    <ActionPanel>
      <ActionPanel.Section title="Open">
        <Action.Open
          title="Open File"
          target={result.filePath}
          icon={Icon.Document}
        />
        <Action.ShowInFinder path={result.filePath} />
        <Action.OpenWith path={result.filePath} />
      </ActionPanel.Section>
      <ActionPanel.Section title="View">
        <Action
          title={viewMode === "list" ? "Switch to Grid View" : "Switch to List View"}
          icon={viewMode === "list" ? Icon.AppWindowGrid3x3 : Icon.List}
          onAction={onToggleView}
          shortcut={{ modifiers: ["cmd"], key: "l" }}
        />
      </ActionPanel.Section>
      <ActionPanel.Section title="Copy">
        <Action.CopyToClipboard
          title="Copy File Path"
          content={result.filePath}
          shortcut={{ modifiers: ["cmd", "shift"], key: "c" }}
        />
        <Action.CopyToClipboard
          title="Copy File Name"
          content={result.fileName}
        />
      </ActionPanel.Section>
    </ActionPanel>
  );
}

// ── List Result Item ──────────────────────────────────────────────────────────
// Exactly 3 accessories ensures consistent right-side alignment:
//   [type pill]  [score pill]  [size · date text]

function ResultItem({
  result,
  showDetail,
  viewMode,
  onToggleView,
}: {
  result: SearchResult;
  showDetail: boolean;
  viewMode: ViewMode;
  onToggleView: () => void;
}) {
  const icon = TYPE_ICONS[result.fileType] ?? Icon.Folder;
  const modifiedDate = result.modified
    ? new Date(result.modified).toLocaleDateString()
    : "";

  const detail = `
### ${result.fileName}

| | |
|---|---|
| **Type** | ${result.fileType} |
| **Score** | ${result.score}% |
| **Size** | ${formatSizeShort(result.sizeBytes)} |
| **Modified** | ${modifiedDate} |
| **Path** | \`${result.filePath.replace(/\\/g, "/")}\` |
`;

  const parentPath = result.filePath
    .replace(/\\/g, "/")
    .split("/")
    .slice(-3, -1)
    .join("/");

  return (
    <List.Item
      icon={{ value: icon, tooltip: result.fileType }}
      title={truncateMiddle(result.fileName, 40)}
      subtitle={truncateMiddle(parentPath, 30)}
      accessories={[
        typeTag(result.fileType),
        scoreTag(result.score),
        {
          text: infoText(result.sizeBytes, result.modified),
          tooltip: `${result.sizeBytes.toLocaleString()} bytes — ${modifiedDate}`,
        },
      ]}
      detail={<List.Item.Detail markdown={detail} />}
      actions={resultActions(result, viewMode, onToggleView)}
    />
  );
}

// ── Grid Result Item ──────────────────────────────────────────────────────────

function GridResultItem({
  result,
  viewMode,
  onToggleView,
}: {
  result: SearchResult;
  viewMode: ViewMode;
  onToggleView: () => void;
}) {
  const icon = TYPE_ICONS[result.fileType] ?? Icon.Folder;
  const isImage = result.fileType === "image";

  return (
    <Grid.Item
      content={
        isImage
          ? { value: result.filePath, tooltip: result.fileName }
          : { value: icon, tooltip: result.fileType }
      }
      title={truncateMiddle(result.fileName, 30)}
      subtitle={`${result.score}%`}
      accessory={{
        text: { value: result.fileType, color: TYPE_COLORS[result.fileType] },
        tooltip: `${result.fileType} — ${formatSizeShort(result.sizeBytes)}`,
      }}
      actions={resultActions(result, viewMode, onToggleView)}
    />
  );
}

// ── Main Search Command ───────────────────────────────────────────────────────

export default function SearchCommand() {
  const { push } = useNavigation();
  const [query, setQuery] = useState("");
  const [activeFilter, setActiveFilter] = useState<string>("all");
  const [showDetail, setShowDetail] = useState(false);
  const [viewMode, setViewMode] = useState<ViewMode>("list");
  const [mergedResults, setMergedResults] = useState<SearchResult[]>([]);
  const [isSemanticLoading, setIsSemanticLoading] = useState(false);
  const semanticAbortRef = useRef<AbortController | null>(null);

  const debouncedQuery = useDebouncedValue(query, 200);

  const { data: indexedCount } = useCachedPromise(getIndexedCount, [], {
    keepPreviousData: true,
  });

  // ── Phase 1: Instant keyword results (fires on every keystroke) ──
  const keywordResults = useMemo(() => {
    const q = query.trim();
    if (!q) return [];
    return keywordSearchLocal(q, 30, activeFilter);
  }, [query, activeFilter]);

  // ── Phase 2: Async semantic results + merge ──
  useEffect(() => {
    const q = debouncedQuery.trim();
    if (!q) {
      setMergedResults([]);
      setIsSemanticLoading(false);
      return;
    }

    // Show keyword results immediately
    setMergedResults(keywordResults);

    // Abort any prior semantic search
    if (semanticAbortRef.current) {
      semanticAbortRef.current.abort();
    }
    const abortController = new AbortController();
    semanticAbortRef.current = abortController;
    setIsSemanticLoading(true);

    let cancelled = false;

    searchDesktop(q, undefined, 30, activeFilter)
      .then((semanticResults) => {
        if (cancelled || abortController.signal.aborted) return;
        const merged = mergeSearchResults(keywordResults, semanticResults);
        setMergedResults(merged);
      })
      .catch((err) => {
        if (cancelled || abortController.signal.aborted) return;
        console.error("Semantic search failed:", err);
        // Keep keyword results visible on semantic failure
      })
      .finally(() => {
        if (!cancelled && !abortController.signal.aborted) {
          setIsSemanticLoading(false);
        }
      });

    return () => {
      cancelled = true;
      abortController.abort();
    };
  }, [debouncedQuery, activeFilter, keywordResults]);

  const handleSearchTextChange = useCallback((text: string) => {
    setQuery(text);
  }, []);

  const toggleViewMode = useCallback(() => {
    setViewMode((v) => (v === "list" ? "grid" : "list"));
  }, []);

  const filtered = mergedResults.filter((r) => r.score >= 50);
  const hasResults = filtered.length > 0;
  const notIndexed = (indexedCount ?? 0) === 0;
  const hasQuery = query.trim().length >= 1;

  // ── Filter dropdown (shared between list and grid) ──
  const filterDropdownItems = (
    <>
      <List.Dropdown.Item title="All Types" value="all" icon={Icon.List} />
      <List.Dropdown.Item title="Images" value="image" icon={Icon.Image} />
      <List.Dropdown.Item title="Audio" value="audio" icon={Icon.Music} />
      <List.Dropdown.Item title="PDFs" value="pdf" icon={Icon.Document} />
      <List.Dropdown.Item title="Text" value="text" icon={Icon.Text} />
      <List.Dropdown.Item title="Videos" value="video" icon={Icon.Video} />
      <List.Dropdown.Item title="Code" value="code" icon={Icon.Code} />
    </>
  );

  // Global actions (when no items selected)
  const globalActions = (
    <ActionPanel>
      <Action
        title="Search by Image"
        icon={Icon.Image}
        onAction={() => push(<ImageSearchCommand />)}
        shortcut={{ modifiers: ["cmd"], key: "i" }}
      />
      <Action
        title={viewMode === "list" ? "Switch to Grid View" : "Switch to List View"}
        icon={viewMode === "list" ? Icon.AppWindowGrid3x3 : Icon.List}
        onAction={toggleViewMode}
        shortcut={{ modifiers: ["cmd"], key: "l" }}
      />
      <Action
        title={showDetail ? "Hide Detail Panel" : "Show Detail Panel"}
        icon={showDetail ? Icon.EyeDisabled : Icon.Eye}
        onAction={() => setShowDetail((v) => !v)}
        shortcut={{ modifiers: ["cmd"], key: "d" }}
      />
      <Action
        title="Open Preferences"
        icon={Icon.Gear}
        onAction={openExtensionPreferences}
      />
    </ActionPanel>
  );

  const searchPlaceholder = notIndexed
    ? "Not indexed yet — run 'Index' first"
    : `Search ${indexedCount} files semantically…`;

  const sectionTitle = isSemanticLoading
    ? `${filtered.length} keyword match${filtered.length !== 1 ? "es" : ""} — loading semantic…`
    : `${filtered.length} result${filtered.length !== 1 ? "s" : ""}`;

  // ── Grid View ───────────────────────────────────────────────────────────────
  if (viewMode === "grid") {
    return (
      <Grid
        isLoading={isSemanticLoading && !hasResults}
        onSearchTextChange={handleSearchTextChange}
        throttle
        columns={5}
        aspectRatio="1"
        fit={Grid.Fit.Contain}
        inset={Grid.Inset.Small}
        searchBarPlaceholder={searchPlaceholder}
        searchBarAccessory={
          <Grid.Dropdown
            tooltip="Filter by file type"
            value={activeFilter}
            onChange={setActiveFilter}
          >
            <Grid.Dropdown.Item title="All Types" value="all" icon={Icon.List} />
            <Grid.Dropdown.Item title="Images" value="image" icon={Icon.Image} />
            <Grid.Dropdown.Item title="Audio" value="audio" icon={Icon.Music} />
            <Grid.Dropdown.Item title="PDFs" value="pdf" icon={Icon.Document} />
            <Grid.Dropdown.Item title="Text" value="text" icon={Icon.Text} />
            <Grid.Dropdown.Item title="Videos" value="video" icon={Icon.Video} />
            <Grid.Dropdown.Item title="Code" value="code" icon={Icon.Code} />
          </Grid.Dropdown>
        }
        actions={globalActions}
      >
        {/* Empty state — no query */}
        {!hasQuery && (
          <Grid.EmptyView
            icon={Icon.MagnifyingGlass}
            title={
              notIndexed ? "Index your folder first" : "Start typing to search"
            }
            description={
              notIndexed
                ? "Run the 'Index Folder' command to build your search index."
                : `Semantically search ${indexedCount} files — just type your query`
            }
          />
        )}

        {/* Searching state */}
        {hasQuery && isSemanticLoading && !hasResults && (
          <Grid.EmptyView
            icon={Icon.Binoculars}
            title="Searching..."
            description={`Looking for "${debouncedQuery}"...`}
          />
        )}

        {/* No results state */}
        {hasQuery && !isSemanticLoading && !hasResults && (
          <Grid.EmptyView
            icon={Icon.XMarkCircle}
            title="No results found"
            description={`Nothing matched "${debouncedQuery}"`}
          />
        )}

        {hasResults && (
          <Grid.Section
            title={sectionTitle}
            subtitle={debouncedQuery}
          >
            {filtered.map((r) => (
              <GridResultItem
                key={r.filePath}
                result={r}
                viewMode={viewMode}
                onToggleView={toggleViewMode}
              />
            ))}
          </Grid.Section>
        )}
      </Grid>
    );
  }

  // ── List View (default) ─────────────────────────────────────────────────────
  return (
    <List
      isLoading={isSemanticLoading && !hasResults}
      isShowingDetail={showDetail && hasResults}
      onSearchTextChange={handleSearchTextChange}
      throttle
      searchBarPlaceholder={searchPlaceholder}
      searchBarAccessory={
        <List.Dropdown
          tooltip="Filter by file type"
          value={activeFilter}
          onChange={setActiveFilter}
        >
          {filterDropdownItems}
        </List.Dropdown>
      }
      actions={globalActions}
    >
      {/* Empty state — no query */}
      {!hasQuery && !isSemanticLoading && (
        <List.EmptyView
          icon={Icon.MagnifyingGlass}
          title={
            notIndexed ? "Index your folder first" : "Start typing to search"
          }
          description={
            notIndexed
              ? "Run the 'Index Folder' command to build your search index."
              : `Semantically search ${indexedCount} files — just type your query`
          }
        />
      )}

      {/* Searching state */}
      {hasQuery && isSemanticLoading && !hasResults && (
        <List.EmptyView
          icon={Icon.Binoculars}
          title="Searching..."
          description={`Looking for "${debouncedQuery}"...`}
        />
      )}

      {/* No results state */}
      {hasQuery && !isSemanticLoading && !hasResults && (
        <List.EmptyView
          icon={Icon.XMarkCircle}
          title="No results found"
          description={`Nothing matched "${debouncedQuery}"`}
        />
      )}

      {hasResults && (
        <List.Section
          title={sectionTitle}
          subtitle={debouncedQuery}
        >
          {filtered.map((r) => (
            <ResultItem
              key={r.filePath}
              result={r}
              showDetail={showDetail}
              viewMode={viewMode}
              onToggleView={toggleViewMode}
            />
          ))}
        </List.Section>
      )}
    </List>
  );
}
